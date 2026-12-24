import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from lyc_nanovllm.layers.activation import SiluAndMul
from lyc_nanovllm.layers.attention import Attention
from lyc_nanovllm.layers.layernorm import RMSNorm
from lyc_nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from lyc_nanovllm.layers.rotary_embedding import get_rope, fused_qk_norm_rope
# embed/lm_head 用现成件：TP=1 下参考的 VocabParallelEmbedding/ParallelLMHead 就坍缩成它们

class Qwen3Attention(nn.Module):  # 这些是默认值，实际随传参而变
    def __init__(self, hidden_size:int, num_heads:int, num_kv_heads:int,
                 max_position:int = 4096 * 32, head_dims:int | None = None,
                 rms_norm_eps: float = 1e-6, qkv_bias: bool = False, 
                 rope_theta:float = 10000, rope_scaling:tuple | None =None) -> None:
        super().__init__()   # ★必须带括号：不带=只是取属性没调用，登记簿没建、第一个 self.x 赋值就炸
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads # 未分卡时的总Q头数
        assert self.total_num_heads % tp_size == 0
        self.num_heads= self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads # 未分卡时的K、V头数
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads  = self.total_num_kv_heads // tp_size

        # A or B，A 非空（非 None）用 A，否则用 B。 
        # config 显式给了 head_dim 就用它（Qwen3 给了 128），没给的模型（LLaMA 系）就退回 hidden÷头数 推算”
        self.head_dims = head_dims or hidden_size // self.total_num_heads 
        self.q_size = self.num_heads * self.head_dims
        self.kv_size = self.num_kv_heads * self.head_dims

        # 原始分数太大会把 softmax 推成 one-hot（注意力“全押一个 token"），除以 √d 把方差归一到 1
        # 这是《Attention Is All You Need》的祖传公式 softmax(QKᵀ/√d)V。它被传给 Attention(...)，
        # scaling 缩的是注意力分数，rope_scaling 是长上下文外推配置（yarn 那个字典）
        self.scaling = self.head_dims ** -0.5 #这里就是 1/√128 也就是除以√d
        self.qkv_bias = qkv_bias

        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dims, self.total_num_heads,
                                          self.total_num_kv_heads,  bias=qkv_bias)
        self.o_proj = RowParallelLinear(self.total_num_heads * self.head_dims, 
                                        hidden_size, bias=False)
        # ★transformers 5.x 给未配置的模型填默认 rope_scaling={"rope_type":"default","factor":1.0}
        #   （"default" 的语义=原味 RoPE 不外推）；get_rope 的 lru_cache 拿参数当 key、dict 不可哈希 →
        #   归一化：空 dict 或 default 类型 → None（真带 yarn/linear 的 dict 保留，进函数被 assert 拦）
        if not rope_scaling or (rope_scaling.get("rope_type") or rope_scaling.get("type") or "") == "default":
            rope_scaling = None
        self.rotary_emb = get_rope(self.head_dims, rotary_dim=self.head_dims, max_position=max_position,
                                   base=rope_theta, rope_scaling=rope_scaling)
        self.attn = Attention(self.num_heads, self.head_dims, self.scaling, self.num_kv_heads)

        if not self.qkv_bias :
            self.q_norm = RMSNorm(self.head_dims, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dims, eps=rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states:torch.Tensor)-> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # [M, 2048] → [M, 16, 128], -1 是“懒得算/不许写死”的占位：总元素数不变的前提下，剩这一维是多少就是多少
        q = q.view(-1, self.num_heads, self.head_dims)
        k = k.view(-1, self.num_kv_heads, self.head_dims)
        v = v.view(-1, self.num_kv_heads, self.head_dims)
        if not self.qkv_bias:
            # 优化步骤 1：q_norm + k_norm + rotary_emb 三次函数调用合成一个 Triton kernel
            q, k = fused_qk_norm_rope(q, k, positions, self.rotary_emb.cos_sin_cache,
                                      self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
        else:
            q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        # # [M, 16, 128] → [M, 2048] flatten(起, 止) = 把第 1 维到最后一维压成一维：16×128 → 2048
        output = self.o_proj(o.flatten(1,-1)) 
        return output

class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size:int, intermediate_size:int, hidden_act:str)->None:
        super().__init__()
        # ★必须叫 gate_up_proj：loader 的名字翻译目标就是它（装载合同），叫别的 get_parameter 找不到
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size]*2,
                                                    bias = False,)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False,)
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul() # 激活函数

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config)->None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dims=getattr(config, 'head_dim', None),   # ★参数名对齐自己的 head_dims；getattr 的字符串'head_dim'是 config.json 的字段名——一行里两个命名合同，各对各的
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(hidden_size=config.hidden_size,
                            intermediate_size=config.intermediate_size,
                            hidden_act=config.hidden_act,)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions:torch.Tensor, hidden_states:torch.Tensor, 
                residual:torch.Tensor | None)->tuple[torch.Tensor, torch.Tensor]:
        # 首层，无残差
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        #其余剩下层，有残差
        else:
            hidden_states, residual = self.input_layernorm(hidden_states,residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual) #??
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

class Qwen3Model(nn.Module):
    def __init__(self, config:Qwen3Config)->None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # num_hidden_layers config.json里面写的是28，相当于往空列表里装28个Qwen3DecoderLayer(config)
        # nn.ModuleList = 记账版 list：普通 list 装 28 个模块，权重不进模型树（state_dict 里消失、
        # .cuda() 不搬）；ModuleList 每塞一个就登记进 _modules——和 nn.Parameter 之于普通张量的关系一模一样
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])

        # 这个norm是28层decoder跑完之后最后的norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids:torch.Tensor, positions: torch.Tensor,)->torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        # 28层跑完后，接结尾的norm，“final norm(修正量， 残差) = 最后一笔和入流 + 归一 → lm_head”
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {   # ★必须带 s——loader 按 getattr(model,"packed_modules_mapping") 查这个名
        "q_proj":("qkv_proj", "q"),
        "k_proj":("qkv_proj", "k"),
        "v_proj":("qkv_proj", "v"),
        "gate_proj":("gate_up_proj", 0),
        "up_proj":("gate_up_proj", 1),
    }

    def __init__(self, config:Qwen3Config)->None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            # tie：两名字一存储——省 311MB；checkpoint 里有冗余的 lm_head.weight，装哪份都一样
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids:torch.Tensor, positions:torch.Tensor,)-> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states:torch.Tensor,)->torch.Tensor:
        # ★先挑末行再投影（省 99% 的大 GEMM）：prefill 时从拼龙里取每条序列最后一行
        #   [Σtok,1024] → [B,1024]；decode 每条本来就 1 行，不用挑
        from lyc_nanovllm.utils.context import get_context
        context = get_context()
        if context.prefill_is:
            indices = context.pf_seqlens_q[1:] - 1   # cu_seqlens_q[1:]−1 = 每条末行的龙内行号
            hidden_states = hidden_states[indices]
        return self.lm_head(hidden_states)







        



        

        