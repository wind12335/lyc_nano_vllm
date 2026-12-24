import triton
import triton.language as tl
import torch
from torch import nn
from lyc_nanovllm.utils.context import get_context

@triton.jit
def store_kvcache_kernel(key_ptr, key_stride,
                         value_ptr, value_stride,
                         k_cache_ptr, v_cache_ptr,
                         slot_mapping_ptr, D: tl.constexpr,):  #constexpr=编译期常量：D=1024 会被特化进指令（编译器可据此做向量化/展开）
    tid = tl.program_id(0) # 一个 program 负责一个 token， 多个并行
    slot = tl.load(slot_mapping_ptr + tid) 
    if slot == -1 : return 
    key_offs = tid * key_stride + tl.arange(0,D)
    value_offs = tid * value_stride + tl.arange(0,D)

    key = tl.load(key_ptr + key_offs)
    value = tl.load(value_ptr + value_offs)
    cache_offs = slot * D + tl.arange(0, D) #真实存储物理地址：池子同样按行拍平——k/v_cache [块, 256, 8, 128] -> [块数,256,1024]
    tl.store(k_cache_ptr + cache_offs, key) #一行写入。k/v 同槽同布局——将来读历史时成对取回
    tl.store(v_cache_ptr + cache_offs, value)

# k_cache/v_cache : [块数, 256, 8, 128]
def store_kv_cache(key:torch.Tensor, value:torch.Tensor, k_cache: torch.Tensor,
                   v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # qkv = x @ Wᵀ  → [M, 4096] -> query=[M,2048]=[M,16,128]，key=[M,1024]=[M,8,128]，
    # value=[M,1024]=[M,8,128] , slot_mapping [1024]
    tokens_num, num_heads, head_dim = key.shape 
    D = num_heads * head_dim  #D = 8×128 =1024：一个 token 的 kv 拍平长度
    
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    #头维步长=128：即 [N,8,128] 内存紧凑，
    assert key.stride(1) == head_dim and value.stride(1) == head_dim

    #池子第 1 维步长=1024：同上，[块,256,1024] 紧凑
    # ② stride 的计算规律（连续张量）：第 i 维的 stride = 它后面所有维度长度的连乘。所以 [块, 256, 8, 128] 
    # 的 stride = (256×8×128, 8×128, 128, 1) = (262144, 1024, 128, 1)——
    # 第 1 维的 stride = 8×128 = 1024 = D，assert 成立 ✓。
    assert k_cache.stride(1) == D and v_cache.stride(1) == D 
    assert slot_mapping.numel() == tokens_num
    store_kvcache_kernel[(tokens_num,)](key, key.stride(0), value, value.stride(0), 
                               k_cache, v_cache, slot_mapping, D)


# 优化步骤 7：这个 kernel 用 num_stages=1（不做软件流水）。
# 原版没有指定，默认 2 级流水。用 bench/scan_flash_attn.py 实测（这张卡上 36 种配置）：
#   2 级流水时 LDS 要 57 KB（一个计算单元只放得下一个线程块）、VGPR 256、寄存器溢出 31 个；
#   关掉流水后 LDS 17 KB、VGPR 207、不溢出，而且快将近一倍：
#   序列长度 512：102.5 → 58.6 µs；1024：263.3 → 141.0 µs；4096：2295 → 1285 µs。
# 最快的块大小仍然是 BLOCK_M=64、BLOCK_N=64、4 个 warp，所以块大小没改，只改了 num_stages。
@triton.jit
def flash_attention_kernel(Q, K, V, Out, #seq_M = Q 的 token 行数（要算多少个 query），seq_N = K 的 token 行数（要看多长的历史）
                           seq_M, seq_N, num_heads, num_kv_heads, scale, causal_offs,
                           s_qtoken, s_qhead, s_ktoken, s_khead, s_vtoken, s_vhead,
                           s_otoken, s_ohead, block_table_ptr,
                           IS_PAGED: tl.constexpr, CAUSAL: tl.constexpr, PAGE: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr
                           ):
    # BLOCK_D（不是 BLOCK_K）：flash attention 的 128 维是整宽一次 dot，没有"K 维循环"——GEMM 习惯命名别带进来
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_head = pid_h // (num_heads // num_kv_heads) #GQA 映射（16q:8kv → q头h 配 kv头 h//2）

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M) # q 的行号（段内相对，0 起）
    d_offs = tl.arange(0, BLOCK_D)  #head_dim 
    m_mask= m_offs[:, None] < seq_M  

    # q 地址 Q是[seq_M,16,128]，这里只取[BLOCK_M, 128]去处理, + pid_h * s_qhead确定了选哪个头
    q_ptr = Q + m_offs[:, None] * s_qtoken + pid_h * s_qhead + d_offs[None, :]
    q = tl.load(q_ptr, mask=m_mask, other=0.0)   # ★裸 load 保持 bf16——scale 不能在这乘（见下）

    # =============== online softmax 三件套初始化 ============
    max_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32) # 至今见过的最大值（大王）
    fenmu = tl.zeros([BLOCK_M], dtype=tl.float32)               # softmax 分母的累加和
    acc = tl.zeros([BLOCK_M,BLOCK_D], dtype=tl.float32)         # 输出的加权和（未归一）

    # 优化步骤 4：因果掩码下，第 pid_m 块 query（行号 m_offs）只需要看列号 n <= m_offs + causal_offs 的 key，
    # 更靠右的列块整块都会被掩掉。原版仍然从 0 扫到 seq_N，一大半计算被浪费。这里把循环上界收到"当前块的最后一行能看到的最后一列"。
    n_end = seq_N
    if CAUSAL:
        n_end = tl.minimum(seq_N, (pid_m + 1) * BLOCK_M + causal_offs)

    for n_block in range(0, n_end, BLOCK_N):
        n_offs = n_block + tl.arange(0, BLOCK_N)
        n_mask = n_offs < seq_N

        if IS_PAGED:  # 如果已经有页缓存块
        # 对于第i个token，blk[i]= 块表[ n_offs[i] // 256 ] 查itoken自己在哪个物理块 tl.load(块表 + 逻辑页号) 
            blk = tl.load(block_table_ptr + (n_offs // PAGE), mask=n_mask, other=0) #blk拿到的是物理块号
            # 页内偏移[i]= n_offs[i] % 256 : itoken在自己页内的第几行
            # row[i]= blk[i] × 256 + 页内偏移[i]: itoken自己的物理门牌
            row = blk * PAGE + n_offs % PAGE
        else :
            row = n_offs

        # k 地址 K是[seq_N,16,128]，这里只取[BLOCK_N, 128]去处理, +kv_head * s_khead确定了选哪个头
        k_ptr = K + row[:, None] * s_ktoken + kv_head * s_khead + d_offs[None,:]
        k = tl.load(k_ptr, mask=n_mask[:, None], other=0.0)

        #[BLOCK_M, 128] @ [BLOCK_N, 128]^t=[BLOCK_M, BLOCK_N]——dot 的【累加器】默认就是 fp32
        # ★scale 乘在分数矩阵上：标量可穿过矩阵乘，(s·q)·kᵀ = s·(q·kᵀ)。之前乘在 q 上会把 q 从
        #   bf16 提升成 fp32（bf16×fp32标量 → 提升到宽的），而 k 还是 bf16 → dot 两侧精度不匹配炸
        qk_t = tl.dot(q, tl.trans(k)) * scale
        qk_t = tl.where(n_mask[None, :], qk_t, float("-inf"))     # 越界列喂 -inf

        # ===== causal 三角（带偏移）=====
        # 段内 m_off 是相对号，绝对位置 = m_off + causal_offset（无缓存=0；有缓存=缓存断点）
        if CAUSAL:
            qk_t = tl.where(n_offs[None, :] <= m_offs[:, None] + causal_offs,
                            qk_t, float("-inf"))

        # ===== online softmax 五行=====
        max_temp = tl.max(qk_t, axis=1)
        max_new = tl.maximum(max_i, max_temp)        # 新的最大值
        alpha = tl.exp(max_i - max_new)              # 旧账 → 新 max 的换算系数
        fenzi = tl.exp(qk_t - max_new[:, None])      # 减 max 防 exp 爆炸；-inf 的格子自然得 0
        fenmu = fenmu * alpha + tl.sum(fenzi, axis=1)
        acc = acc * alpha[:, None]                   # 旧加权和按新 max 重缩放

        v_ptr = V + row[:, None] * s_vtoken + kv_head * s_vhead + d_offs[None, :]
        v = tl.load(v_ptr, mask=n_mask[:, None], other=0.0)
        acc += tl.dot(fenzi.to(v.dtype), v)        # ★fenzi 是 exp 的产物(fp32)、v 是 bf16——dot 两侧必须
                                                   #  同精度：把概率降到 bf16（标准 FA 做法，累加器仍 fp32）
        max_i = max_new

    o = acc / fenmu[:, None]                         # 最终归一：Σp·v / Σp
    out_ptr = Out + m_offs[:, None] * s_otoken + pid_h * s_ohead + d_offs[None, :]
    tl.store(out_ptr, o, m_mask)             # 越界行不写回



def launch_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      scale:float= None, k_cache=None, v_cache=None, block_table=None, 
                      seq_len=None, causal:bool = None , causal_offs: int = 0,
                      out: torch.Tensor | None = None):
    seq_M , num_heads , head_dim = q.shape #seq_M 是 Q的token行数
    # Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
                        #  └──┬──┘  └─┬─┘
                        #  打分矩阵  缩放
    num_kv_heads = k.shape[1] if k is not None else k_cache.shape[-2]   # ★shape[-2]：中括号取的是张量元素，.shape[-2] 才是维度长度
    if scale is None:
        scale = head_dim ** -0.5
    if causal is None: # 因果掩码
        # 修复（优化步骤 2 顺带）：原版是 (block_table is None) or (causal_offs > 0)。
        # 一个 prefill 批里同时有"前缀命中"和"没命中"的序列时，没命中的那条也走分页模式、causal_offs == 0，
        # 会被算成非因果（前面的 token 看到了后面的）。分页模式下该不该加因果掩码取决于 q 的长度是否 > 1。
        causal = (block_table is None) or (causal_offs > 0) or (seq_M > 1)
    # 优化步骤 7：可以由调用方传进一块已经分配好的输出切片，各序列直接写进去，省掉后面的 torch.cat
    if out is None:
        out = torch.empty_like(q)

    if block_table is None: # 无kv缓存 prefill
    # key 的 Token 维步长、key 的 Head 维步长、value 的 Token 维步长、value 的 Head 维步长
    #  key/value张量:[M,8,128]
        k_token, k_heads, v_token, v_heads = k.stride(0), k.stride(1), v.stride(0), v.stride(1)
        #N取的就是本段 k 有多少行（一行表示一个token）,bt占位（PAGED=False 不会读它）
        seq_N, bt, is_paged = k.shape[0], q, False 
        BLOCK_M = 64
    else:
        # k/v cache张量：[块数, 256, 8, 128] 
        k_token, k_heads, v_token, v_heads = k_cache.stride(1), k_cache.stride(2), v_cache.stride(1), v_cache.stride(2)
        # 这里的bt是真正的分页寻址的查表指针
        seq_N, bt, is_paged = seq_len, block_table, True #seq_N 是 K的token行数
        k, v = k_cache, v_cache
        BLOCK_M = 16

    grid = (triton.cdiv(seq_M, BLOCK_M), num_heads)
    flash_attention_kernel[grid](q, k, v, out,
                                 seq_M, seq_N, num_heads, num_kv_heads, scale, causal_offs,
                                 q.stride(0), q.stride(1), k_token, k_heads, v_token, v_heads,
                                 out.stride(0), out.stride(1), bt, 
                                 is_paged, causal, 256, 
                                 BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_D=head_dim,
                                 num_stages=1)   # 优化步骤 7：关掉软件流水，见 kernel 上方的说明
    return out
    
# ====================== 批处理的 decode attention（优化步骤 2）======================
# 原版 decode 时每个 decoder 层做三件多余的事：
#   ① context.context_len.tolist()：一次 GPU→CPU 同步（每层都让 CPU 停下来等 GPU）
#   ② 对每条序列单独 launch 一次 flash_attention_kernel（B=4 时每层 4 次、每步 112 次）
#   ③ torch.cat(outs) 把各条序列的输出拼起来（又多一个 kernel）
# 这三样在 decode 这种"每个 kernel 只有几微秒"的阶段里，开销比 attention 本身还大。
# 下面这个 kernel 一次 launch 处理整个 batch：grid = (序列数, q 头数)，每个 program 负责一条序列的一个 q 头。
# 序列长度、块表都在 kernel 里从显存读，CPU 不需要知道具体数值——这也是能录进 HIP Graph 的前提。
@triton.jit
def _paged_decode_kernel(Q, K_CACHE, V_CACHE, OUT, CONTEXT_LENS, BLOCK_TABLES, scale,
                         s_qt, s_qh, s_kt, s_kh, s_vt, s_vh, s_ot, s_oh, s_bt,
                         GROUP: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    cur_batch = tl.program_id(0)                 # 第几条序列
    cur_q_head = tl.program_id(1)                # 第几个 q 头
    cur_kv_head = cur_q_head // GROUP            # GQA：每 GROUP 个 q 头共用一个 kv 头
    seq_len = tl.load(CONTEXT_LENS + cur_batch)  # 这条序列的上下文长度（从显存读）

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(Q + cur_batch * s_qt + cur_q_head * s_qh + offs_d)             # [D]，只有 1 个 query，不用 tl.dot
    k_ptrs = K_CACHE + cur_kv_head * s_kh + offs_d[None, :]
    v_ptrs = V_CACHE + cur_kv_head * s_vh + offs_d[None, :]

    m_i = tl.full([1], float("-inf"), tl.float32)     # online softmax：到目前为止的最大值
    l_i = tl.zeros([1], tl.float32)                   # 分母的累加和
    acc = tl.zeros([BLOCK_D], tl.float32)             # 输出的加权和

    for start_n in range(0, seq_len, BLOCK_N):
        # 块表里查出这一段 token 所在的物理块：slot = 块号 × PAGE + 块内偏移
        block_id = tl.load(BLOCK_TABLES + cur_batch * s_bt + start_n // PAGE)
        offs_token = block_id * PAGE + start_n % PAGE + offs_n
        mask = start_n + offs_n < seq_len
        k = tl.load(k_ptrs + offs_token[:, None] * s_kt, mask=mask[:, None], other=0.0)     # [BLOCK_N, D]
        qk = tl.sum(q[None, :].to(tl.float32) * k.to(tl.float32), axis=1) * scale          # [BLOCK_N]
        qk = tl.where(mask, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0, keep_dims=True))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0, keep_dims=True)
        acc = acc * alpha
        v = tl.load(v_ptrs + offs_token[:, None] * s_vt, mask=mask[:, None], other=0.0)
        acc += tl.sum(p[:, None] * v.to(tl.float32), axis=0)
        m_i = m_new

    l_i = tl.where(l_i == 0.0, 1.0, l_i)           # 序列长度为 0 的行（HIP Graph 里补位的）输出 0，而不是 0/0 = NaN
    out = acc / l_i
    tl.store(OUT + cur_batch * s_ot + cur_q_head * s_oh + offs_d, out.to(OUT.dtype.element_ty))


# 步骤 2 的这个 kernel 现在只用于两种情况：batch >= 16（那时 B×16 个线程块已经够填满 80 个计算单元，分片没有收益），
# 以及不开图的 eager 模式（瓶颈在 CPU 发射，kernel 本身快慢看不出来）。
# 配置来自扫描（bench/scan_decode_attn.py，结果在 优化记录/scan_decode_*.txt）：
#   B=16、上下文 1024：BLOCK_N=128、2 个 warp 是 100 µs，4 个 warp 是 113 µs → 取 2；
#   B=1、4 时 4 个 warp 反而快 15%～20%（128/4：48、56 µs；128/2：58、66 µs），但那些 batch 在图模式下走的是下面的 split-K 版。
# 步骤 2 当时的配置是 BLOCK_N=64、4 个 warp（B=4 时 83 µs）。
DECODE_BLOCK_N = 128
DECODE_NUM_WARPS = 2


def paged_decode_single_kernel(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                               context_lens: torch.Tensor, block_tables: torch.Tensor, scale: float):
    """不分片的版本（一个线程块负责一条序列的一个 q 头，串行扫完整条序列）。整个 batch 一次 launch。"""
    B, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[-2]
    page = k_cache.shape[1]
    # 这个 kernel 每次迭代只查一次块表，前提是一个 [BLOCK_N] 的迭代不跨页（PAGE 能被 BLOCK_N 整除）。
    # 现在是 256 % 128 == 0；如果为了调寄存器把 BLOCK_N 改成 96、192 之类，会静默读到别的页。
    assert page % DECODE_BLOCK_N == 0, f"PAGE({page}) 必须是 BLOCK_N({DECODE_BLOCK_N}) 的整数倍"
    assert num_heads % num_kv_heads == 0
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    assert context_lens.is_contiguous() and block_tables.stride(1) == 1
    out = torch.empty_like(q)
    _paged_decode_kernel[(B, num_heads)](
        q, k_cache, v_cache, out, context_lens, block_tables, scale,
        q.stride(0), q.stride(1), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(1), v_cache.stride(2), out.stride(0), out.stride(1), block_tables.stride(0),
        GROUP=num_heads // num_kv_heads, PAGE=page, BLOCK_N=DECODE_BLOCK_N, BLOCK_D=head_dim,
        num_warps=DECODE_NUM_WARPS)
    return out


# ====================== decode attention 的 split-K 版（优化步骤 6）======================
# 为什么改：步骤 5 用 HIP Graph 把 CPU 的发射开销去掉之后，decode 每步约 5 ms，瓶颈转到了 GPU 上的 kernel。
# 用 hipprof --pmc 看上面的 _paged_decode_kernel（B=4、上下文 1024）：
#     线程块数 64（少于 80 个计算单元）；只达到 191 GB/s（上限约 1300）；计算单元忙碌 13.6%、访存单元忙碌 12.2%
# 两边都在等 → 延迟受限：每个 program 串行地"读一块 K → 归约 → 读一块 V → 归约"，读的时候不算、算的时候不读。
# 做法两条：
#   ① 切分（flash-decoding 的思路）：把每条序列的 KV 长度切成若干片，每片一个 program，并行度乘上片数。
#      各片写出"部分输出 + log(sum exp)"，第二个 kernel 把它们合并。合并是固定顺序的，没有原子操作，结果确定。
#   ② 手动预取：算当前块之前先把下一块的 K/V 读请求发出去，让访存和计算重叠。
# 片数只看 batch（录图时每个档位是已知的），不看上下文长度（那个只在显存里，录图时不知道）。
# 没有采用 tl.dot（矩阵单元）的写法：实测更慢、有寄存器溢出，而且要把概率 p 降到 bf16，精度会变差。
# 下面两个 kernel 里 p 和 V 的乘积保持 fp32，误差和步骤 2 的版本一样（约 5e-4）。
#
# 扫描实测（bench/scan_decode_attn.py，录进图里背靠背执行，每次的 GPU 时间）：
#   B=1、上下文 1024：16.2 µs（不分片 48.3）     B=4、上下文 1024：36.5 µs（不分片 83.1）
#   B=4、上下文 256： 19.8 µs（不分片 19.7）      B=16、上下文 1024：不分片 100 µs，分片没有收益 → 保留不分片

@triton.jit
def _decode_split_fp32_stage1(Q, K_CACHE, V_CACHE, CONTEXT_LENS, BLOCK_TABLES, OUT, MID_O, MID_LSE, scale,
                              s_qt, s_qh, s_kt, s_kh, s_vt, s_vh, s_ot, s_oh, s_bt,
                              s_mid_b, s_mid_h, s_mid_s, s_lse_b, s_lse_h, s_lse_s,
                              GROUP: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
                              NUM_SPLITS: tl.constexpr, MIN_SPLIT: tl.constexpr, SINGLE: tl.constexpr):
    tl.static_assert(PAGE % BLOCK_N == 0, "一个 tile 不能跨页：BLOCK_N 必须整除 PAGE")
    cur_batch = tl.program_id(0)                  # 第几条序列
    cur_q_head = tl.program_id(1)                 # 第几个 q 头
    split = tl.program_id(2)                      # 第几片
    cur_kv_head = cur_q_head // GROUP
    seq_len = tl.load(CONTEXT_LENS + cur_batch)

    # ---- 切分：每片长度 = max(ceil(seq_len/片数), MIN_SPLIT)，再向上取整到 BLOCK_N 的整数倍 ----
    # 长序列被均分成 NUM_SPLITS 片；短序列用不满这么多片，多出来的片是空的（只写一个 -inf）。
    per = tl.maximum(tl.cdiv(seq_len, NUM_SPLITS), MIN_SPLIT)
    per = tl.cdiv(per, BLOCK_N) * BLOCK_N
    split_start = split * per
    split_end = tl.minimum(split_start + per, seq_len)

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.full([1], float("-inf"), tl.float32)     # 这一片里的在线 softmax 状态
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([BLOCK_D], tl.float32)

    # 空片（split_start >= split_end：短序列用不满这么多片，或者长度为 0 的补位行）：下面 n_tiles 算出来 <= 0，循环一次都不执行。
    # 这里不用 if 把整段计算包起来：运行时条件的 if 里定义的变量，在外面用会编译不过。
    q = tl.load(Q + cur_batch * s_qt + cur_q_head * s_qh + offs_d).to(tl.float32) * scale
    k_ptrs = K_CACHE + cur_kv_head * s_kh + offs_d[None, :]
    v_ptrs = V_CACHE + cur_kv_head * s_vh + offs_d[None, :]
    bt_row = BLOCK_TABLES + cur_batch * s_bt
    n_tiles = tl.cdiv(split_end - split_start, BLOCK_N)

    # 第 0 块（空片：块表的读取和 K/V 的读取都带掩码，什么都不读）
    blk0 = tl.load(bt_row + split_start // PAGE, mask=n_tiles > 0, other=0)
    row0 = blk0 * PAGE + split_start % PAGE + offs_n
    mask0 = (split_start + offs_n < split_end) & (n_tiles > 0)
    k_cur = tl.load(k_ptrs + row0[:, None] * s_kt, mask=mask0[:, None], other=0.0)
    v_cur = tl.load(v_ptrs + row0[:, None] * s_vt, mask=mask0[:, None], other=0.0)

    for t in range(0, n_tiles):
        start_n = split_start + t * BLOCK_N
        nxt = start_n + BLOCK_N
        has_next = t + 1 < n_tiles
        k_nxt = k_cur                                # 占位：让下面 if 里的赋值在 if 外可见
        v_nxt = v_cur
        if has_next:                                # ① 先把下一块的读请求发出去
            blk_n = tl.load(bt_row + nxt // PAGE)
            row_n = blk_n * PAGE + nxt % PAGE + offs_n
            mask_n = nxt + offs_n < split_end
            k_nxt = tl.load(k_ptrs + row_n[:, None] * s_kt, mask=mask_n[:, None], other=0.0)
            v_nxt = tl.load(v_ptrs + row_n[:, None] * s_vt, mask=mask_n[:, None], other=0.0)
        # ② 再算当前块：这段时间里下一块的数据在路上
        mask = start_n + offs_n < split_end
        qk = tl.sum(q[None, :] * k_cur.to(tl.float32), axis=1)                  # [BLOCK_N] fp32
        qk = tl.where(mask, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0, keep_dims=True))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0, keep_dims=True)
        acc = acc * alpha + tl.sum(p[:, None] * v_cur.to(tl.float32), axis=0)    # p 和 V 都保持 fp32
        m_i = m_new
        k_cur = k_nxt
        v_cur = v_nxt

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe                               # 空片：acc 是 0，输出也是 0
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_safe), float("-inf"))   # 空片：-inf（合并时权重为 0）
    if SINGLE:                                       # 只有 1 片：不需要第二阶段，直接写最终结果
        tl.store(OUT + cur_batch * s_ot + cur_q_head * s_oh + offs_d, out.to(OUT.dtype.element_ty))
    else:
        tl.store(MID_O + cur_batch * s_mid_b + cur_q_head * s_mid_h + split * s_mid_s + offs_d, out)

    if not SINGLE:
        # lse 是形状 [1] 的块，store 的指针也得是同样形状的块
        tl.store(MID_LSE + cur_batch * s_lse_b + cur_q_head * s_lse_h + split * s_lse_s + tl.arange(0, 1), lse)


@triton.jit
def _decode_split_fp32_stage2(MID_O, MID_LSE, OUT, s_mid_b, s_mid_h, s_mid_s, s_lse_b, s_lse_h, s_lse_s, s_ot, s_oh,
                              NUM_SPLITS: tl.constexpr, BLOCK_D: tl.constexpr):
    """把一条序列一个 q 头的 NUM_SPLITS 个部分结果合成一个：
       out = Σ_s w_s·o_s / Σ_s w_s，w_s = exp(lse_s − max_s lse_s)。全是 -inf（长度 0）时输出 0。"""
    cur_batch = tl.program_id(0)
    cur_q_head = tl.program_id(1)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, BLOCK_D)
    lse = tl.load(MID_LSE + cur_batch * s_lse_b + cur_q_head * s_lse_h + offs_s * s_lse_s)   # [S]
    m = tl.max(lse, axis=0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)   # 先避开 -inf − -inf = NaN
    w = tl.exp(lse - m_safe)                         # 空片：exp(-inf) = 0
    o = tl.load(MID_O + cur_batch * s_mid_b + cur_q_head * s_mid_h + offs_s[:, None] * s_mid_s + offs_d[None, :],
                mask=(w > 0.0)[:, None], other=0.0)  # 空片的不读
    out = tl.sum(o * w[:, None], axis=0) / tl.sum(w, axis=0)
    out = tl.where(m == float("-inf"), 0.0, out)    # 整条序列长度 0（图里的补位行）→ 0
    tl.store(OUT + cur_batch * s_ot + cur_q_head * s_oh + offs_d, out.to(OUT.dtype.element_ty))


# 工作区：按 (设备, Hq, 片数, D) 缓存。第一次调用时分配，之后地址不变——这是能录进 HIP Graph 的前提
# （捕获前的预热会把它分配好；捕获期间不会再分配）。
_WS: dict = {}


def _split_workspace(n_rows: int, Hq: int, S: int, D: int, device):
    key = (device.index, Hq, S, D)
    ws = _WS.get(key)
    if ws is None or ws[0].shape[0] < n_rows:
        n = max(n_rows, 128)                        # 引擎最多 128 条序列，一次分够
        ws = (torch.empty((n, Hq, S, D), dtype=torch.float32, device=device),
              torch.empty((n, Hq, S), dtype=torch.float32, device=device))
        _WS[key] = ws
    return ws


# split-K 每层要多发一个合并 kernel。eager 模式下瓶颈在 CPU 发射（一次 launch 约 90 µs），多发 28 个 kernel
# 反而让每步慢了约 3 ms（实测 20.30 → 23.25 ms）；只有 HIP Graph 模式（发射开销没了、瓶颈在 GPU）才值得。
# 所以默认关着，由 ModelRunner.capture_cudagraph 在录图之前打开。
SPLIT_K_ENABLED = False


def decode_attention_config(B: int):
    """按 batch 选方案，返回 (片数, BLOCK_N, warp 数)；片数为 0 表示用不分片的 kernel。
    片数取 2 的幂（第二个 kernel 里要用 tl.arange），只看 batch，不看上下文长度。"""
    if not SPLIT_K_ENABLED or B >= 16:            # B >= 16 时 B×16 个线程块已经够填满计算单元，分片没有收益
        return 0, DECODE_BLOCK_N, DECODE_NUM_WARPS
    splits = 1                                    # 让 "batch × 片数" 大约到 32：B=1,2 → 16 片；B=3,4 → 8 片；B=5..8 → 4 片；B=9..15 → 2 片
    while splits * 2 <= 32 // B and splits < 16:
        splits *= 2
    return splits, *((128, 4) if B <= 2 else (64, 2))


def paged_decode_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                           context_lens: torch.Tensor, block_tables: torch.Tensor, scale: float):
    """decode 的 attention，整个 batch 一次 launch。q [B, Hq, D]；context_lens int32 [B]；block_tables int32 [B, 最大块数]。
    batch < 16 时用 split-K 版（多一个合并 kernel），否则用不分片的版本。"""
    B, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[-2]
    page = k_cache.shape[1]
    assert num_heads % num_kv_heads == 0
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    assert context_lens.is_contiguous() and block_tables.stride(1) == 1
    num_splits, block_n, num_warps = decode_attention_config(B)
    if num_splits == 0:
        return paged_decode_single_kernel(q, k_cache, v_cache, context_lens, block_tables, scale)
    assert page % block_n == 0, f"PAGE({page}) 必须是 BLOCK_N({block_n}) 的整数倍"
    single = False
    out = torch.empty_like(q)
    mid_o, mid_lse = _split_workspace(B, num_heads, num_splits, head_dim, q.device)
    strides = (mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2))
    _decode_split_fp32_stage1[(B, num_heads, num_splits)](
        q, k_cache, v_cache, context_lens, block_tables, out, mid_o, mid_lse, scale,
        q.stride(0), q.stride(1), k_cache.stride(1), k_cache.stride(2), v_cache.stride(1), v_cache.stride(2),
        out.stride(0), out.stride(1), block_tables.stride(0), *strides,
        GROUP=num_heads // num_kv_heads, PAGE=page, BLOCK_N=block_n, BLOCK_D=head_dim,
        NUM_SPLITS=num_splits, MIN_SPLIT=128, SINGLE=single, num_warps=num_warps, num_stages=1)
    _decode_split_fp32_stage2[(B, num_heads)](mid_o, mid_lse, out, *strides, out.stride(0), out.stride(1),
                                              NUM_SPLITS=num_splits, BLOCK_D=head_dim, num_warps=2, num_stages=1)
    return out


class Attention(nn.Module):

    def __init__(self, num_heads, head_dims, scale, num_kv_heads):
        super().__init__()
        self.head_dims = head_dims
        self.num_heads = num_heads
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        #空张量占位="池子还没建" , 得在modelrunner.py的allocate_kv_cache才接入
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q:torch.Tensor, k:torch.Tensor, v:torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        #池子存在才写（numel=元素数；空张量=0 跳过——warmup 期间）
        if k_cache.numel() and v_cache.numel():
            store_kv_cache(k, v, k_cache, v_cache, context.slot_mapping)   # ★参数别蒸发

        if context.prefill_is:
            # 优化步骤 4：优先用 prepare_prefill 存好的 CPU 列表；没有的话（别的调用方直接 set_context）才退回 .tolist()
            cu_q = context.pf_seqlens_q_list if context.pf_seqlens_q_list is not None else context.pf_seqlens_q.tolist()
            cu_k = context.pf_seqlens_k_list if context.pf_seqlens_k_list is not None else context.pf_seqlens_k.tolist()
            # 优化步骤 7：各序列直接写进同一块输出（按各自在"龙"里的位置切片），不再 torch.cat（每层省一个 kernel）
            out = torch.empty_like(q)
            for i in range(len(cu_q) - 1):
                if context.block_tables is None:
                    launch_flash_attn(q[cu_q[i]:cu_q[i+1]], k[cu_k[i]:cu_k[i+1]], v[cu_k[i]:cu_k[i+1]],
                                      scale=self.scale, out=out[cu_q[i]:cu_q[i+1]])
                else:
                    seq_len = cu_k[i+1] - cu_k[i]
                    cached = seq_len - (cu_q[i+1] - cu_q[i])
                    launch_flash_attn(q[cu_q[i]:cu_q[i+1]], None, None, scale=self.scale,
                                     k_cache=k_cache, v_cache=v_cache,
                                     block_table=context.block_tables[i],
                                     seq_len=seq_len, causal_offs=cached, out=out[cu_q[i]:cu_q[i+1]])
            return out
        else:
            # ④ decode：每条 1 个 query，逐条分页读自己的历史
            #   causal 不传 → wrapper 自动 False（单 query 看全部=天然因果）
            # 优化步骤 2：整个 batch 一次 launch（原来：每条序列一次 + 每层一次同步 + 一次 cat）
            return paged_decode_attention(q, k_cache, v_cache, context.context_len, context.block_tables, self.scale)


