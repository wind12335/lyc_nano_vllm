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

    for n_block in range(0, seq_N, BLOCK_N):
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
                      seq_len=None, causal:bool = None , causal_offs: int = 0):
    seq_M , num_heads , head_dim = q.shape #seq_M 是 Q的token行数
    # Attention(Q, K, V) = softmax( Q·Kᵀ / √d ) · V
                        #  └──┬──┘  └─┬─┘
                        #  打分矩阵  缩放
    num_kv_heads = k.shape[1] if k is not None else k_cache.shape[-2]   # ★shape[-2]：中括号取的是张量元素，.shape[-2] 才是维度长度
    if scale is None:
        scale = head_dim ** -0.5
    if causal is None: # 因果掩码
        causal = (block_table is None) or (causal_offs > 0)   # ★参数名 causal_offs——改名涟漪又忘了跟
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
                                 BLOCK_M=BLOCK_M, BLOCK_N=64, BLOCK_D=head_dim)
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
            cu_q = context.pf_seqlens_q.tolist()   # 龙的 q 段边界
            cu_k = context.pf_seqlens_k.tolist()   # 龙的 k 段边界
            outs = []
            for i in range(len(cu_q) - 1):          # 逐段切龙
                qs = q[cu_q[i]:cu_q[i+1]]           # 本段 q [lq, 16, 128]
                if context.block_tables is None:
                    # ② 无缓存：连续模式——k/v 就是刚算出的张量，切同段直接喂
                    outs.append(launch_flash_attn(
                        qs, k[cu_k[i]:cu_k[i+1]], v[cu_k[i]:cu_k[i+1]],
                        scale=self.scale))
                else:
                    # ③ 有缓存：分页模式——历史在池里按块表读；q 是后缀段，三角要右移 cached 格
                    seq_len = cu_k[i+1] - cu_k[i]           # 本条全长（视野）
                    cached  = seq_len - (cu_q[i+1] - cu_q[i])  # 缓存接住的 token 数 = 三角偏移量
                    outs.append(launch_flash_attn(
                        qs, None, None, scale=self.scale,
                        k_cache=k_cache, v_cache=v_cache,
                        block_table=context.block_tables[i],  # 本条那行块号
                        seq_len=seq_len, causal_offs=cached))
            return torch.cat(outs, dim=0)          # 拼回龙序 [M, 16, 128
        else:
            # ④ decode：每条 1 个 query，逐条分页读自己的历史
            #   causal 不传 → wrapper 自动 False（单 query 看全部=天然因果）
            outs = []
            for b, l in enumerate(context.context_len.tolist()):
                outs.append(launch_flash_attn(
                    q[b:b+1], None, None, scale=self.scale,
                    k_cache=k_cache, v_cache=v_cache,
                    block_table=context.block_tables[b], seq_len=l))
            return torch.cat(outs, dim=0)          # [B, 16, 128]


