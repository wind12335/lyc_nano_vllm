"""诊断第二刀：kernel 单测 + SDPA 换芯整机测。
跑法：cd nano-vllm-learning && python -m lyc_nanovllm.test_kernel_diag
判定：A 错 → kernel 本体有 bug（NaN/不对拍）
     A 对 B 错 → kernel 无罪，模型其余部分（rope/loader/norm 装配）有雷
     A 对 B 对 → attention 调用姿势（Context 传参）有问题"""
import os
import torch
import torch.nn.functional as F
import torch.distributed as dist

if not dist.is_initialized():
    dist.init_process_group("gloo", init_method=f"file:///tmp/lyc_diag2_{os.getpid()}", world_size=1, rank=0)

print("========== 测 A：kernel 单测（连续 + causal）==========")
from lyc_nanovllm.layers.attention import launch_flash_attn
torch.manual_seed(0)
Lq, Hq, Hkv, D = 37, 16, 8, 128
scale = D ** -0.5
q = torch.randn(Lq, Hq, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(Lq, Hkv, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(Lq, Hkv, D, device="cuda", dtype=torch.bfloat16)
out = launch_flash_attn(q, k, v)
s = (q[:, 0].float() @ k[:, 0].float().T) * scale                # ★q[:,0]=第0个q头（q[0]是token0的全部头）
m = torch.tril(torch.ones(Lq, Lq, device="cuda")).bool()
ref = torch.softmax(s.masked_fill(~m, float("-inf")), -1) @ v[:, 0].float()
print("连续+causal allclose:", torch.allclose(out[:, 0].float(), ref, atol=1e-2),   # ★out[:,0]=头0全token
      "| 输出含 NaN:", torch.isnan(out).any().item())

print()
print("========== 测 A2：kernel 单测（分页 decode）==========")
pool_k = torch.randn(8, 256, Hkv, D, device="cuda", dtype=torch.bfloat16)
pool_v = torch.randn(8, 256, Hkv, D, device="cuda", dtype=torch.bfloat16)
bt = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
seq_len = 300
q1 = torch.randn(1, Hq, D, device="cuda", dtype=torch.bfloat16)
out2 = launch_flash_attn(q1, None, None, k_cache=pool_k, v_cache=pool_v,
                         block_table=bt, seq_len=seq_len)
hk = pool_k[bt.long()].reshape(-1, Hkv, D)[:seq_len]            # 手工 gather 参考（含尾块截断）
hv = pool_v[bt.long()].reshape(-1, Hkv, D)[:seq_len]
p = torch.softmax((q1[0, 0].float() @ hk[:, 0].float().T) * scale, -1)
ref2 = p @ hv[:, 0].float()
print("分页 decode allclose:", torch.allclose(out2[0, 0].float(), ref2, atol=1e-2),
      "| 输出含 NaN:", torch.isnan(out2).any().item())

print()
print("========== 测 B：attention 换 SDPA，整机对拍 HF ==========")
import lyc_nanovllm.layers.attention as attn_mod
from lyc_nanovllm.utils.context import get_context
_orig_forward = attn_mod.Attention.forward

def sdpa_forward(self, q, k, v):
    ctx = get_context()
    cu_q = ctx.pf_seqlens_q.tolist(); cu_k = ctx.pf_seqlens_k.tolist()
    outs = []
    for i in range(len(cu_q) - 1):
        o = F.scaled_dot_product_attention(
            q[cu_q[i]:cu_q[i+1]].transpose(0,1), k[cu_k[i]:cu_k[i+1]].transpose(0,1),
            v[cu_k[i]:cu_k[i+1]].transpose(0,1),
            is_causal=True, scale=self.scale, enable_gqa=True)
        outs.append(o.transpose(0,1))
    return torch.cat(outs)

from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from lyc_nanovllm.models.Qwen3 import Qwen3ForCausalLM
from lyc_nanovllm.utils.loader import load_model
from lyc_nanovllm.utils.context import set_context, reset_context
MODEL_PATH = "/home/wind12335/workspace/nano-vllm-learning/models"

attn_mod.Attention.forward = sdpa_forward          # ★换芯
hf_config = AutoConfig.from_pretrained(MODEL_PATH)
old = torch.get_default_dtype()
torch.set_default_dtype(hf_config.torch_dtype); torch.set_default_device("cuda")
model = Qwen3ForCausalLM(hf_config); load_model(model, MODEL_PATH)
torch.set_default_device("cpu"); torch.set_default_dtype(old)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
ids = tok.encode("北京市是中国的")
ids_t = torch.tensor(ids, device="cuda"); pos_t = torch.arange(len(ids), device="cuda")
cu = torch.tensor([0, len(ids)], dtype=torch.int32, device="cuda")
set_context(prefill_is=True, pf_seqlens_q=cu, pf_seqlens_k=cu, max_seqlen_q=len(ids), max_seqlen_k=len(ids),
            slot_mapping=torch.zeros(0, dtype=torch.int32, device="cuda"))
with torch.inference_mode():
    logits = model.compute_logits(model(ids_t, pos_t))[0].float()
reset_context()
hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).cuda().eval()
with torch.inference_mode():
    ref = hf(torch.tensor([ids], device="cuda")).logits[0, -1].float()
print("SDPA 换芯后 allclose:", torch.allclose(logits, ref, atol=1e-2), "| 含 NaN:", torch.isnan(logits).any().item())
