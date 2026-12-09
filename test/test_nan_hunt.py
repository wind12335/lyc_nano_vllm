"""诊断第三刀：逐部件巡检，找 NaN 出生的那一站。
跑法：cd nano-vllm-learning && python -m lyc_nanovllm.test_nan_hunt
读法：从上往下第一行出现 True 的地方 = 案发现场"""
import os
import torch
import torch.nn.functional as F
import torch.distributed as dist

if not dist.is_initialized():
    dist.init_process_group("gloo", init_method=f"file:///tmp/lyc_diag3_{os.getpid()}", world_size=1, rank=0)

from transformers import AutoTokenizer, AutoConfig
from lyc_nanovllm.models.Qwen3 import Qwen3ForCausalLM
from lyc_nanovllm.utils.loader import load_model
from lyc_nanovllm.utils.context import set_context, reset_context

MODEL_PATH = "/home/wind12335/workspace/nano-vllm-learning/models"
tag = lambda t, x: print(f"{t:34s} NaN={torch.isnan(x).any().item()}  "
                         f"abs.max={x.float().abs().max().item():.3e}")

hf_config = AutoConfig.from_pretrained(MODEL_PATH)
old = torch.get_default_dtype()
torch.set_default_dtype(hf_config.torch_dtype); torch.set_default_device("cuda")
model = Qwen3ForCausalLM(hf_config); load_model(model, MODEL_PATH)
torch.set_default_device("cpu"); torch.set_default_dtype(old)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
ids = torch.tensor(tok.encode("北京市是中国的"), device="cuda")
pos = torch.arange(len(ids), device="cuda")
cu = torch.tensor([0, len(ids)], dtype=torch.int32, device="cuda")
set_context(prefill_is=True, pf_seqlens_q=cu, pf_seqlens_k=cu, max_seqlen_q=len(ids), max_seqlen_k=len(ids),
            slot_mapping=torch.zeros(0, dtype=torch.int32, device="cuda"))
with torch.inference_mode():
    m = model.model                                   # Qwen3Model
    tag("① embed 输出", m.embed_tokens(ids))

    layer = m.layers[0]
    h = m.embed_tokens(ids)
    h, residual = layer.input_layernorm(h), h
    tag("② input_layernorm", h)

    attn = layer.self_attn
    qkv = attn.qkv_proj(h)
    tag("③ qkv_proj 输出", qkv)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q = q.view(-1, attn.num_heads, attn.head_dims)
    k = k.view(-1, attn.num_kv_heads, attn.head_dims)
    v = v.view(-1, attn.num_kv_heads, attn.head_dims)
    tag("④ q_norm(q)", attn.q_norm(q))
    tag("⑤ k_norm(k)", attn.k_norm(k))
    q2, k2 = attn.rotary_emb(pos, q, attn.q_norm(q)), None
    # rope 返回二元组，重新调一次取两份
    qr, kr = attn.rotary_emb(pos, attn.q_norm(q), attn.k_norm(k))
    tag("⑥ rope 后 q", qr); tag("⑦ rope 后 k", kr)

    o = F.scaled_dot_product_attention(qr.transpose(0,1), kr.transpose(0,1),
                                       attn.k_norm(k).transpose(0,1) if False else v.transpose(0,1),
                                       is_causal=True, scale=attn.scaling, enable_gqa=True).transpose(0,1)
    tag("⑧ sdpa 注意力输出", o)
    tag("⑨ o_proj 输出", attn.o_proj(o.flatten(1, -1)))

    h2, res2 = layer.post_attention_layernorm(attn.o_proj(o.flatten(1, -1)), residual)
    tag("⑩ post_attention_layernorm", h2)
    gu = layer.mlp.gate_up_proj(h2)
    tag("⑪ gate_up_proj 输出", gu)
    act = layer.mlp.act_fn(gu)
    tag("⑫ SiluAndMul 输出", act)
    tag("⑬ down_proj 输出", layer.mlp.down_proj(act))

    # 完整跑一层 + 28 层
    h3, r3 = layer(pos, m.embed_tokens(ids), None)
    tag("⑭ 完整第 0 层输出", h3)
    hid = m(ids, pos)
    tag("⑮ 28 层全程 hidden", hid)
    lg = model.compute_logits(hid)
    tag("⑯ logits", lg)
reset_context()
