import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, hidden_size:int , eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    # @torch.compile   # E 线优化再加：现在保持 eager 透明，便于对拍调试
    def rms_forward(self, x:torch.Tensor) -> torch.Tensor:
        #这个x实际应该是[M,1024] M=token个数，embedding是[151936,1024]所以查完表就是[M,1024]
        orig_dtype = x.dtype # 数据精度先记下，之后具体计算要升fp32
        x = x.float() # 升float32

        # x = torch.tensor([[1., 2., 3., 4.], [2., 4., 6., 8.]])
        # x.pow(2).mean(dim=-1)         tensor([7.5, 30.0])     形状 [2]   ← 维度没了
        # x.pow(2).mean(dim=-1, keepdim=True)   tensor([[7.5], [30.0]]) 形状 [2,1] ← 留了座位
        var = x.pow(2).mean(dim=-1, keepdim = True)

        #原地乘 1/√(var+eps)：把每行拉到均方根 1。rsqrt=先开方再取倒数，一个指令
        x.mul_(torch.rsqrt(var + self.eps)) 
        # 转回之前的精度，再乘weight，让 weight 乘法在 bf16 域完成
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    # @torch.compile
    def add_rms_forward(self, x:torch.Tensor, residual: torch.Tensor):
        orig_dtype = x.dtype
        #残差相加也在 float32 做：两个 bf16 相加同样丢精度；
        x = x.float().add_(residual.float())
        # 新残差 就是 加过上一次residual的x
        residual = x.to(orig_dtype)

        var = x.pow(2).mean(dim = -1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)

        #二元组：归一结果喂下一站（attn/mlp），新残差传给本层下一处 norm——qwen3.py:154/:156 的接法
        return x, residual

    def forward(self, x:torch.Tensor, residual: torch.Tensor | None = None,
                )-> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # 分流器: 同一个类两种用法，调用方（qwen3.py:152 首层 vs :154/:156 后续）用第二参有无来选
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
"""
实际情况
embed 查表 ──▶ h₀
│
▼ 第 0 层
  input_layernorm(h₀)            ← ★纯版（residual=None）：全网络唯一一次——
  │                                 此刻还没有任何积累，h₀ 自己就是流的本体
  │  纯版本身不管记账——h₀ 入账由调用方那行元组赋值完成：
  │  hidden_states, residual = input_layernorm(hidden_states), hidden_states
  ▼
  attn 出来 a₀ ──▶ post_ln(a₀, r=h₀)   ← 残差版：和 = a₀+h₀，和入流（r←a₀+h₀），归一喂 MLP
  ▼
  mlp 出来 m₀ ──▶ (hidden=m₀, residual=a₀+h₀) 传给下一层
│
▼ 第 1..27 层（每层两个 norm 全是残差版）
  input_ln(m_{l-1}, r)   → 和入流，归一喂 attn
  post_ln(a_l, r)        → 和入流，归一喂 mlp
│
▼ 28 层跑完
  final norm(hidden, residual)    ← 残差版：最后一笔和入流 + 归一 → lm_head
"""
        
