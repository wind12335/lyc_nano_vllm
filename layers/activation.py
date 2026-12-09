import torch
from torch import nn
import torch.nn.functional as F
# source ~/.venv/bin/activate
class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        #沿最后一维对半切：chunk 返回视图不拷贝；
        # x=[…,0:3072) gate 半区，y=[…,3072:6144) up 半区
        x, y = x.chunk(2,-1)
        # 输出 = silu(gate) ⊙ up        silu(x)=x·sigmoid(x)，⊙=逐元素乘
        return F.silu(x) * y