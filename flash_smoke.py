"""flash-attn 安装冒烟测试：验证 torch2.8 的 wheel 在 torch2.11 上真的能算（不止能 import）。
测 nano-vllm 用到的两个接口，各自与手写参考对拍。通过即删本文件。"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"

print("== 0. import（符号不匹配会在这里炸）==")
import flash_attn
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
print("flash_attn 版本:", flash_attn.__version__)

# ---------- 1. flash_attn_varlen_func（nano-vllm prefill 路径，attention.py:96）----------
print("== 1. varlen_func vs 手写参考 ==")
L1, L2, Hq, Hkv, D = 10, 3, 4, 2, 64  # 两条变长序列，GQA：4 个 q 头共享 2 个 kv 头
q = torch.randn(L1 + L2, Hq, D, device=dev, dtype=torch.bfloat16)
k = torch.randn(L1 + L2, Hkv, D, device=dev, dtype=torch.bfloat16)
v = torch.randn(L1 + L2, Hkv, D, device=dev, dtype=torch.bfloat16)
cu = torch.tensor([0, L1, L1 + L2], dtype=torch.int32, device=dev)
out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                             max_seqlen_q=L1, max_seqlen_k=L1, causal=True)
# 手写参考：逐序列 softmax(QK^T/sqrt(d) + tril) V，GQA 用 repeat_interleave
def ref_one(qs, ks, vs):
    ks = ks.repeat_interleave(Hq // Hkv, dim=1)
    vs = vs.repeat_interleave(Hq // Hkv, dim=1)
    s = (qs.float().transpose(0, 1) @ ks.float().transpose(0, 1).transpose(1, 2)) / D ** 0.5
    n = qs.shape[0]
    mask = torch.tril(torch.ones(n, n, device=dev, dtype=torch.bool))
    s = s.masked_fill(~mask, float("-inf"))
    return (F.softmax(s, dim=-1) @ vs.float().transpose(0, 1)).transpose(0, 1)
ref = torch.cat([ref_one(q[:L1], k[:L1], v[:L1]), ref_one(q[L1:], k[L1:], v[L1:])])
print("   varlen 最大误差:", (out.float() - ref).abs().max().item(), "→", "PASS" if torch.allclose(out.float(), ref, atol=2e-2) else "FAIL")

# ---------- 2. flash_attn_with_kvcache（nano-vllm decode 路径，attention.py:106）----------
print("== 2. with_kvcache（分块 KV 池读侧）vs 手写参考 ==")
BLK, NBLK, NKV = 4, 4, 10  # 块大小 4，池 4 块，实际 KV 长 10（2 个整块 + 1 个半块）
pool_k = torch.randn(NBLK, BLK, Hkv, D, device=dev, dtype=torch.bfloat16)
pool_v = torch.randn(NBLK, BLK, Hkv, D, device=dev, dtype=torch.bfloat16)
block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=dev)  # 序列 0 用块 0,1,2
q1 = torch.randn(1, Hq, D, device=dev, dtype=torch.bfloat16)           # decode：单 query
out2 = flash_attn_with_kvcache(q=q1, k_cache=pool_k, v_cache=pool_v,
                               block_table=block_table, cache_seqlens=torch.tensor([NKV], dtype=torch.int32, device=dev),
                               causal=True)
# 手写参考：按块表把池中前 10 个 k/v 拼回稠密序列
kk = torch.cat([pool_k[0], pool_k[1], pool_k[2][:2]])  # 4+4+2=10
vv = torch.cat([pool_v[0], pool_v[1], pool_v[2][:2]])
s = (q1.float().transpose(0, 1) @ kk.repeat_interleave(Hq // Hkv, dim=1).float().transpose(0, 1).transpose(1, 2)) / D ** 0.5
ref2 = (F.softmax(s, dim=-1) @ vv.repeat_interleave(Hq // Hkv, dim=1).float().transpose(0, 1)).transpose(0, 1)
print("   kvcache 最大误差:", (out2.float() - ref2).abs().max().item(), "→", "PASS" if torch.allclose(out2.float(), ref2, atol=2e-2) else "FAIL")

print("\n全部 PASS = torch2.8 wheel 在 torch2.11 上可用，S0 环境就绪")
