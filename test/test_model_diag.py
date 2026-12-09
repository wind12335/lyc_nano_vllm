"""四线会师诊断第一刀：模型侧 vs HF 对拍。
跑法：cd nano-vllm-learning && python -m lyc_nanovllm.test_model_diag
判定：top5 一致 → 模型侧无罪，凶在引擎侧（decode 循环/positions/采样）
     top5 不一致 → 凶在模型侧（loader/rope/norm/你的 kernel），再切第二刀"""
import os
import torch
import torch.distributed as dist

if not dist.is_initialized():   # Linear 构造要查 world_size
    dist.init_process_group("gloo", init_method=f"file:///tmp/lyc_diag_{os.getpid()}", world_size=1, rank=0)

from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from lyc_nanovllm.models.Qwen3 import Qwen3ForCausalLM
from lyc_nanovllm.utils.loader import load_model
from lyc_nanovllm.utils.context import set_context, reset_context

MODEL_PATH = "/home/wind12335/workspace/nano-vllm-learning/models"

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
ids = tok.encode("北京市是中国的")
print("prompt ids:", ids)

# ---------- 你的模型 ----------
hf_config = AutoConfig.from_pretrained(MODEL_PATH)
old_dtype = torch.get_default_dtype()
torch.set_default_dtype(hf_config.torch_dtype)
torch.set_default_device("cuda")
model = Qwen3ForCausalLM(hf_config)
load_model(model, MODEL_PATH)                       # 你的 loader
torch.set_default_device("cpu")
torch.set_default_dtype(old_dtype)

ids_t = torch.tensor(ids, device="cuda", dtype=torch.int64)
pos_t = torch.arange(len(ids), device="cuda")
cu = torch.tensor([0, len(ids)], dtype=torch.int32, device="cuda")
set_context(prefill_is=True, pf_seqlens_q=cu, pf_seqlens_k=cu, max_seqlen_q=len(ids), max_seqlen_k=len(ids),
            slot_mapping=torch.zeros(0, dtype=torch.int32, device="cuda"))
with torch.inference_mode():
    logits_mine = model.compute_logits(model(ids_t, pos_t))[0].float()   # 末行 logits [151936]
reset_context()

# ---------- HF 参考 ----------
hf = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16).cuda().eval()
with torch.inference_mode():
    logits_hf = hf(torch.tensor([ids], device="cuda")).logits[0, -1].float()

top = lambda t, n=5: torch.topk(t, n)
vm, vh = top(logits_mine), top(logits_hf)
print()
print("你的 top5:", [(i.item(), round(v.item(), 2)) for i, v in zip(vm.indices, vm.values)])
print("HF  top5:", [(i.item(), round(v.item(), 2)) for i, v in zip(vh.indices, vh.values)])
print()
print("logits allclose(atol=1e-2):", torch.allclose(logits_mine, logits_hf, atol=1e-2))
print("你的 logits 含 NaN:", torch.isnan(logits_mine).any().item(),
      "| 含 inf:", torch.isinf(logits_mine).any().item(),
      "| 全相等:", (logits_mine == logits_mine[0]).all().item())
print("第一个 token 应该是:", tok.decode([vm.indices[0].item()]), "(HF: ", tok.decode([vh.indices[0].item()]), ")")
