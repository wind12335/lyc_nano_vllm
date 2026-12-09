"""手搓 Flash Attention（triton 版）——从 triton_learning/triton_flashattn.py 迁移改造而来。

与原版的差异（六处手术，骨架的 online softmax 五行原样保留）：
  ① BLOCK_D 32→128：head_dim 整宽一次吃下，d 维掩码全删（原 32 只能算 128 维的前 32 维）
  ② grid 升二维 (M块, 头)：每个 program 管一个 q 头的一个 M 块；kv_head = pid_h // (Hq//Hkv) 做 GQA 映射
  ③ causal 三角掩码（带 causal_offset：有前缀缓存时 q 段在 k 轴上的绝对起点）
  ④ K/V 寻址双路：PAGED=False 连续（prefill 无缓存，k/v 就是刚算出的张量）
                    PAGED=True  查块表（decode/有缓存，k/v 是池子 [块数,256,8,128]）
                    行号 row = 块号×256 + 块内偏移 —— 槽号公式本尊
  ⑤ stride 改两级（token/头）：直接适配 3D 张量 [M, 头, 128]
  ⑥ varlen 拼龙：host 侧按 cu_seqlens 切段逐段调用，kernel 不感知（段内坐标从 0 起，causal 直接比大小）

两种调用模式（wrapper flash_attn 的入口约定）：
  连续：flash_attn(q[Lq,16,128], k[Lk,8,128], v[Lk,8,128], scale)                  ← 无缓存 prefill 段
  分页：flash_attn(q[·,16,128], k_cache=池, v_cache=池, block_table=一条的块号,
                   seq_len=本条全长, causal_offset=缓存断点)                        ← decode / 有缓存 prefill

自测：python flash_attn_triton.py （与手写 softmax 参考对拍：①连续+causal ②分页 decode）
"""
import torch
import triton
import triton.language as tl


@triton.jit
def flash_attn_kernel(Q, K, V, Out,
                      M, N, num_heads, num_kv_heads, scale, causal_offset,
                      s_qt, s_qh, s_kt, s_kh, s_vt, s_vh, s_ot, s_oh,
                      block_table_ptr,
                      PAGE: tl.constexpr,
                      CAUSAL: tl.constexpr, PAGED: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # ===== 手术②：头维进 grid；GQA 映射（16q:8kv → q头h 配 kv头 h//2）=====
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_head = pid_h // (num_heads // num_kv_heads)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # q 的行号（段内相对，0 起）
    d_off = tl.arange(0, BLOCK_D)                     # 手术①：128 整宽，无需 d 维掩码
    m_mask = m_off[:, None] < M                       # 只剩"最后一块不满"的行掩码

    # q 地址 = 行×s_qt + 本头偏移×s_qh + 列；load 时越界行补 0（算出垃圾但 store 时会被掩掉）
    q_ptr = Q + m_off[:, None] * s_qt + pid_h * s_qh + d_off[None, :]
    q = tl.load(q_ptr, mask=m_mask, other=0.0) * scale   # 缩放提前乘进 q（等价于除 √d）

    # ===== online softmax 三件套初始化（原版五行，原样迁移）=====
    max_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # 至今见过的最大值（大王）
    fenmu = tl.zeros([BLOCK_M], dtype=tl.float32)                # softmax 分母的累加和
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)         # 输出的加权和（未归一）

    for n_block in range(0, N, BLOCK_N):
        n_off = n_block + tl.arange(0, BLOCK_N)
        n_mask = n_off < N

        # ===== 手术④：行号双路 —— 连续 vs 查块表 =====
        if PAGED:
            # 本条块表：逻辑块号 n//256 → 物理块号；行号 = 槽号公式
            blk = tl.load(block_table_ptr + n_off // PAGE, mask=n_mask, other=0)
            row = blk * PAGE + n_off % PAGE          # ★slot = 块号×256 + 块内偏移
        else:
            row = n_off                              # 连续张量：行号直接用

        k_ptr = K + row[:, None] * s_kt + kv_head * s_kh + d_off[None, :]
        k = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        qk_t = tl.dot(q, tl.trans(k))                # [BLOCK_M, BLOCK_N]，fp32 累加
        qk_t = tl.where(n_mask[None, :], qk_t, float("-inf"))     # 越界列喂 -inf

        # ===== 手术③：causal 三角（带偏移）=====
        # 段内 m_off 是相对号，绝对位置 = m_off + causal_offset（无缓存=0；有缓存=缓存断点）
        if CAUSAL:
            qk_t = tl.where(n_off[None, :] <= m_off[:, None] + causal_offset,
                            qk_t, float("-inf"))

        # ===== online softmax 五行（你的原版，一字未改）=====
        max_temp = tl.max(qk_t, axis=1)
        max_new = tl.maximum(max_i, max_temp)        # 新大王登基
        alpha = tl.exp(max_i - max_new)              # 旧账 → 新 max 的换算系数
        fenzi = tl.exp(qk_t - max_new[:, None])      # 减 max 防 exp 爆炸；-inf 的格子自然得 0
        fenmu = fenmu * alpha + tl.sum(fenzi, axis=1)
        acc = acc * alpha[:, None]                   # 旧加权和按新 max 重缩放

        v_ptr = V + row[:, None] * s_vt + kv_head * s_vh + d_off[None, :]
        v = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(fenzi, v)                      # 本块贡献直接累加（未归一的优点）
        max_i = max_new

    o = acc / fenmu[:, None]                         # 最终归一：Σp·v / Σp
    out_ptr = Out + m_off[:, None] * s_ot + pid_h * s_oh + d_off[None, :]
    tl.store(out_ptr, o, mask=m_mask)                # 越界行不写回


def flash_attn(q: torch.Tensor, k=None, v=None, scale: float = None,
               k_cache=None, v_cache=None, block_table=None, seq_len=None,
               causal_offset: int = 0, causal: bool = None):
    """统一入口。q [Lq, Hq, D]（D 必须 =128 即 BLOCK_D）。
    连续模式：传 k/v [Lk, Hkv, D]（无缓存 prefill 段）
    分页模式：传 k_cache/v_cache [块数, 256, Hkv, D] + block_table[int 张量, 本条的块号] + seq_len
    causal：None=自动（连续→True；分页 decode→False；分页 prefill 带 causal_offset→True）
    """
    M, H, D = q.shape
    Hkv = k.shape[1] if k is not None else k_cache.shape[-2]
    if scale is None:
        scale = D ** -0.5
    if causal is None:
        causal = (block_table is None) or (causal_offset > 0)
    out = torch.empty_like(q)

    if block_table is None:                          # ---- 连续模式 ----
        kt, kh, vt, vh = k.stride(0), k.stride(1), v.stride(0), v.stride(1)
        N, bt, paged = k.shape[0], q, False          # bt 占位（PAGED=False 不会读它）
        BLOCK_M = 64
    else:                                            # ---- 分页模式 ----
        # 池子 [块数, 256, Hkv, D]：dim1（256槽那维）的步长 = Hkv*D = 行距；dim2 = 头距 —— 与连续张量同构！
        kt, kh, vt, vh = k_cache.stride(1), k_cache.stride(2), v_cache.stride(1), v_cache.stride(2)
        N, bt, paged = seq_len, block_table, True
        k, v = k_cache, v_cache
        BLOCK_M = 16                                 # decode q_len=1；tl.dot 最小 16，开 16 浪费最小

    grid = (triton.cdiv(M, BLOCK_M), H)              # 手术②：二维 grid（M 块 × 头）
    flash_attn_kernel[grid](q, k, v, out,
        M, N, H, Hkv, scale, causal_offset,
        q.stride(0), q.stride(1), kt, kh, vt, vh, out.stride(0), out.stride(1),
        bt, PAGE=256, CAUSAL=causal, PAGED=paged,
        BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_D=D)
    return out


# ============================ 自测（想跑再跑）============================
if __name__ == "__main__":
    torch.manual_seed(0)
    Hq, Hkv, D = 16, 8, 128
    scale = D ** -0.5

    # ---- 测①：连续 + causal（无缓存 prefill 段）----
    Lq = 37                                          # 故意不整除 BLOCK：练"最后一块不满"
    q = torch.randn(Lq, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(Lq, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(Lq, Hkv, D, device="cuda", dtype=torch.bfloat16)
    out = flash_attn(q, k, v, scale)
    # 手写参考：第 0 个 q 头（配第 0 个 kv 头）——★q[:,0] 才是"第0个头"，q[0] 是"token0的全部头"
    s = (q[:, 0].float() @ k[:, 0].float().T) * scale
    mask = torch.tril(torch.ones(Lq, Lq, device="cuda")).bool()
    ref = torch.softmax(s.masked_fill(~mask, float("-inf")), -1) @ v[:, 0].float()
    print("① 连续+causal 对拍:", torch.allclose(out[0].float(), ref, atol=1e-2))

    # ---- 测②：分页 decode（查块表 + 尾块截断）----
    pool_k = torch.randn(8, 256, Hkv, D, device="cuda", dtype=torch.bfloat16)   # 假池：8 块
    pool_v = torch.randn(8, 256, Hkv, D, device="cuda", dtype=torch.bfloat16)
    bt = torch.tensor([5, 2], device="cuda", dtype=torch.int32)                 # 这条占了块5、块2
    seq_len = 300                                    # 256(块5满) + 44(块2的尾块) —— 练尾块截断！
    q1 = torch.randn(1, Hq, D, device="cuda", dtype=torch.bfloat16)
    out2 = flash_attn(q1, k_cache=pool_k, v_cache=pool_v,
                      block_table=bt, seq_len=seq_len, scale=scale)
    # 手写参考：按块表 gather → 拍平取前 300 行 → 无 mask softmax（单 query 看全部=天然因果）
    hk = pool_k[bt].reshape(-1, Hkv, D)[:seq_len]    # [300, 8, 128] ←★尾块截断就在这
    hv = pool_v[bt].reshape(-1, Hkv, D)[:seq_len]
    p = torch.softmax((q1[0, 0].float() @ hk[:, 0].float().T) * scale, -1)
    ref2 = p @ hv[:, 0].float()
    print("② 分页 decode 对拍:", torch.allclose(out2[0, 0].float(), ref2, atol=1e-2))
    print("（若块2的尾块没截断、读了脏行，②会立刻 False——这是分页正确性的照妖镜）")
