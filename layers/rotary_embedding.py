"""Rotary Embedding —— 新增"q_norm + k_norm + RoPE 三合一"的 Triton kernel（优化步骤 1）。

原版每个 decoder 层要做三次函数调用：q_norm(q)、k_norm(k)、rotary_emb(positions, q, k)，
（加了 @torch.compile 之后）每次调用在 CPU 侧要 213 µs。这里把三者合成一个 Triton kernel：
一次 launch（21 µs）把归一化和旋转都做完。

数值流程和原版的 eager 写法逐步对齐：
  q_norm / k_norm：升 fp32 → var = mean(x^2) → x * rsqrt(var + eps) → 转回 bf16 → 乘 weight
  RoPE：把 128 维劈成前后两半 x1、x2 → y1 = x1*cos - x2*sin，y2 = x1*sin + x2*cos → 转回 bf16
"""
import torch
from torch import nn
import triton
import triton.language as tl
from functools import lru_cache


@triton.jit
def _qk_norm_rope_kernel(Q, K, QO, KO, POS, COS_SIN, QW, KW,
                         s_qt, s_qh, s_kt, s_kh, s_qot, s_qoh, s_kot, s_koh, s_cs, eps,
                         GROUP: tl.constexpr, HALF: tl.constexpr):
    """每个 program 负责一个 token 的一组头：GROUP 个 q 头（共用第 kvh 个 kv 头）+ 第 kvh 个 k 头。"""
    tok = tl.program_id(0)
    kvh = tl.program_id(1)
    pos = tl.load(POS + tok)
    h1 = tl.arange(0, HALF)                 # 前一半维度
    h2 = HALF + tl.arange(0, HALF)          # 后一半维度
    cos = tl.load(COS_SIN + pos * s_cs + h1)        # cos_sin_cache 的一行是 [cos(64) | sin(64)]
    sin = tl.load(COS_SIN + pos * s_cs + h2)

    # ---------- q：GROUP 个头 ----------
    qh = kvh * GROUP + tl.arange(0, GROUP)                 # [GROUP] 这几个 q 头的编号
    qbase = Q + tok * s_qt + qh[:, None] * s_qh
    x1 = tl.load(qbase + h1[None, :]).to(tl.float32)       # [GROUP, HALF]
    x2 = tl.load(qbase + h2[None, :]).to(tl.float32)
    var = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF)       # [GROUP]
    inv = tl.math.rsqrt(var + eps)[:, None]
    qw1 = tl.load(QW + h1).to(tl.float32)[None, :]
    qw2 = tl.load(QW + h2).to(tl.float32)[None, :]
    a1 = ((x1 * inv).to(QO.dtype.element_ty).to(tl.float32) * qw1).to(QO.dtype.element_ty).to(tl.float32)
    a2 = ((x2 * inv).to(QO.dtype.element_ty).to(tl.float32) * qw2).to(QO.dtype.element_ty).to(tl.float32)
    qobase = QO + tok * s_qot + qh[:, None] * s_qoh
    tl.store(qobase + h1[None, :], (a1 * cos[None, :] - a2 * sin[None, :]).to(QO.dtype.element_ty))
    tl.store(qobase + h2[None, :], (a1 * sin[None, :] + a2 * cos[None, :]).to(QO.dtype.element_ty))

    # ---------- k：1 个头 ----------
    kbase = K + tok * s_kt + kvh * s_kh
    y1 = tl.load(kbase + h1).to(tl.float32)
    y2 = tl.load(kbase + h2).to(tl.float32)
    kvar = (tl.sum(y1 * y1, axis=0) + tl.sum(y2 * y2, axis=0)) / (2 * HALF)
    kinv = tl.math.rsqrt(kvar + eps)
    kw1 = tl.load(KW + h1).to(tl.float32)
    kw2 = tl.load(KW + h2).to(tl.float32)
    b1 = ((y1 * kinv).to(KO.dtype.element_ty).to(tl.float32) * kw1).to(KO.dtype.element_ty).to(tl.float32)
    b2 = ((y2 * kinv).to(KO.dtype.element_ty).to(tl.float32) * kw2).to(KO.dtype.element_ty).to(tl.float32)
    kobase = KO + tok * s_kot + kvh * s_koh
    tl.store(kobase + h1, (b1 * cos - b2 * sin).to(KO.dtype.element_ty))
    tl.store(kobase + h2, (b1 * sin + b2 * cos).to(KO.dtype.element_ty))


def fused_qk_norm_rope(q, k, positions, cos_sin_cache, q_weight, k_weight, eps):
    """q [M, Hq, D]、k [M, Hkv, D]（D 是偶数）。返回 (新的 q, 新的 k)，形状和步长不变。"""
    M, HQ, D = q.shape
    HKV = k.shape[1]
    # 这个 kernel 假定：q 头数能被 kv 头数整除（GQA）；head_dim 是偶数；GROUP 和 HALF 都是 2 的幂（tl.arange 的要求）。
    # 不满足时不会报错，而是静默算错（多出来的 q 头永远不被写），所以在这里拦住。
    assert HQ % HKV == 0 and D % 2 == 0, "只支持 Hq 能被 Hkv 整除、head_dim 为偶数的情况"
    group, half = HQ // HKV, D // 2
    assert group & (group - 1) == 0 and half & (half - 1) == 0, "GROUP 和 head_dim/2 都必须是 2 的幂"
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and cos_sin_cache.stride(-1) == 1
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    _qk_norm_rope_kernel[(M, HKV)](
        q, k, qo, ko, positions, cos_sin_cache, q_weight, k_weight,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        qo.stride(0), qo.stride(1), ko.stride(0), ko.stride(1), cos_sin_cache.stride(0), eps,
        GROUP=group, HALF=half, num_warps=2)
    return qo, ko


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    #对一个头向量做旋转（被 q、k 各调一次）。
    x1, x2 = torch.chunk(x.float(), 2, -1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_size: int, rotary_dim: int, max_position_embeddings: int, base: float) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)          # [max_position, 1, 128]
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        # 纯 PyTorch 的版本，保留作对拍参考；模型里走的是上面的 fused_qk_norm_rope
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)


@lru_cache(1)
def get_rope(head_size: int, rotary_dim: int, max_position: int,
             base: float, rope_scaling: dict | None = None, ):
    assert rope_scaling is None
    return RotaryEmbedding(head_size, rotary_dim, max_position, base)
