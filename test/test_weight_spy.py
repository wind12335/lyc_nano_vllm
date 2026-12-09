"""诊断第四刀：融合板为何是零——给 qkv 板的 weight_loader 装间谍。
跑法：cd nano-vllm-learning && python -m lyc_nanovllm.test_weight_spy"""
import os
import torch
import torch.distributed as dist

if not dist.is_initialized():
    dist.init_process_group("gloo", init_method=f"file:///tmp/lyc_diag4_{os.getpid()}", world_size=1, rank=0)

from transformers import AutoConfig
from lyc_nanovllm.models.Qwen3 import Qwen3ForCausalLM
from lyc_nanovllm.utils.loader import load_model
from safetensors import safe_open

MODEL_PATH = "/home/wind12335/workspace/nano-vllm-learning/models"

hf_config = AutoConfig.from_pretrained(MODEL_PATH)
old = torch.get_default_dtype()
torch.set_default_dtype(hf_config.torch_dtype); torch.set_default_device("cuda")
model = Qwen3ForCausalLM(hf_config)                       # ★只建不装
torch.set_default_device("cpu"); torch.set_default_dtype(old)

# ---- 装间谍：直接挂在【参数对象】身上（loader getattr 的就是这里）----
param = model.get_parameter("model.layers.0.self_attn.qkv_proj.weight")
orig_loader = param.weight_loader
log = []
def spy(p, w, sid):
    log.append((sid, tuple(w.shape), round(w.abs().max().item(), 3)))
    before = p.abs().max().item()
    orig_loader(p, w, sid)
    log.append(("写后", before, round(p.abs().max().item(), 3)))
param.weight_loader = spy

print("装载前 qkv 板: max =", round(param.abs().max().item(), 4))
load_model(model, MODEL_PATH)
print("装载后 qkv 板: max =", round(param.abs().max().item(), 4))
print()
print("间谍日志（应见 q/k/v 三次调用，每次写后 max 应变成非零）:")
for entry in log:
    print("   ", entry)
print()
if not log:
    print("★★★ 一次都没被调——packed 分支根本没走到这块板！")
print()
# ---- 对照组：整块直拷的板 ----
for name in ["model.layers.0.self_attn.o_proj.weight",
             "model.layers.0.mlp.down_proj.weight",
             "model.layers.0.mlp.gate_up_proj.weight",
             "model.embed_tokens.weight"]:
    w = model.get_parameter(name)
    print(f"{name:48s} max={w.abs().max().item():.4f}")
print()
# ---- checkpoint 侧真值对照 ----
with safe_open(os.path.join(MODEL_PATH, "model.safetensors"), "pt", "cpu") as f:
    for n in ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"]:
        t = f.get_tensor(n)
        print(f"checkpoint {n}: max={t.abs().max().item():.4f}")
