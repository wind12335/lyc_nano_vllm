import torch

from functools import lru_cache
from torch import nn
# source ~/.venv/bin/activate
def apply_rotary_emb(x:torch.Tensor, cos:torch.Tensor, sin:torch.Tensor
                     )-> torch.Tensor:
    #对一个头向量做旋转（被 q、k 各调一次）。
    #x是q的话 x [1024,16,128]，cos/sin [1024,1,64]（1=头维占位，向 16 头广播）
    #x是k的话 x [1024,8,128]，cos/sin [1024,1,64]（1=头维占位，向 8 头广播）

    x1, x2 = torch.chunk(x.float(),2,-1)

    y1 = x1 * cos - x2 * sin #二维旋转公式实部：(x1,x2) 旋转 θ 后的第一坐标
    y2 = x1 * sin + x2 * cos #虚部：第二坐标。cos/sin 自动广播到 16 个头——同一 token 所有头转同一角度

    return torch.cat((y1,y2), dim=-1).to(x.dtype) # 拼回128维并转回bf16精度（dtype是属性，不加括号）

class RotaryEmbedding(nn.Module):
    def __init__(self, head_size:int, rotary_dim: int, max_position_embeddings:int, base: float
                 )-> None:
        # head_size是每个头的维度(0.6B是128维),取自config.json中的head_dim
        # rotary_dim是旋转的维度(有的模型架构如GPT-NeoX，128维只取前64维旋转，nano-vllm这里全旋转)
        # max_position_embeddings 位置表覆盖的最大座位号，config.json 里是 40960
        # base取config.json中的rope_theta值，这里是 1e6（一百万！不是1e-6，写错输出全废）
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size #只进行全维度旋转
        # 每2个维度 一个角 i 从 0..63，freq_i = 1/10000^(2i/128)
        inv_freq = 1.0 / (base**(torch.arange(0,rotary_dim,2, dtype=torch.float)/ rotary_dim))

        t =torch.arange(max_position_embeddings , dtype= torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)

        cos = freqs.cos()  
        sin = freqs.sin()

        #[40960,128]→[40960,1,128]（1=头维占位）；
        cache = torch.cat((cos,sin),dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    # @torch.compile   # E 线优化再加，学习期保持 eager 透明
    def forward(self, positions:torch.Tensor, query:torch.Tensor, key:torch.Tensor
                )-> tuple[torch.Tensor, torch.Tensor]:
        # 这个position可能从以下4个场景得到
        # | 场景 | positions 的值 | 长度 M | 说明 |
        # | --- | --- | --- | --- |
        # | 新 prompt 1024 token 的 prefill | [0, 1, 2, ..., 1023] | 1024 | 全新序列才从 0 连续编号（docstring 例子是这个，所以你印象里 M=1024——那是例子不是默认） |
        # | 前缀缓存命中 256 的 prefill | [256, 257, ..., 511] | 256 | 只算后缀 256 个 token，位置从 256 接着编、不重置为 0（A 线讲过的伏笔：range(cached, seqlen)） |
        # | decode 某一步 | [513] | 1 | 只转新 token 这一个，查第 513 行（历史 k 写池前已转过） |
        # | 拼批 prefill A(512)+B(256) | [0..511, 0..255] | 768 | 第二条序列的值归零重编——位置是“序列内的位置”，不是全局的 |
        
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        
        # 旋转 q、k 转同一套角度，之后 q·k 才只剩"角差"=相对位置
        ro_query = apply_rotary_emb(query, cos, sin)
        ro_key = apply_rotary_emb(key,cos,sin)
        return ro_query, ro_key   # ★返回旋转后的！

@lru_cache(1) # 只缓存一份
#缓存装饰器：同参数 tuple 只真正执行一次。28 层每层都 get_rope(128,128,40960,1e6)——
# 如果不缓存：就建 28 个对象、28 份 21MB 的表；缓存后全模型共享 1 个（这就是它存在的全部理由）
def get_rope(head_size: int, rotary_dim: int, max_position: int, 
             base: float, rope_scaling: dict | None = None,):
    assert rope_scaling is None #
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
    


