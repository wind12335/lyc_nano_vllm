"""SiluAndMul —— Triton 版（优化步骤 1）。
原版是 `F.silu(x.chunk(2)[0]) * x.chunk(2)[1]` 加 @torch.compile。
换成手写 Triton 的原因同 RMSNorm：一次 torch.compile 调用在 CPU 侧要 213 µs，一次 Triton launch 只要 21 µs。
数值流程和 eager 写法一致：silu 的结果先转回 bf16，再和 up 相乘。
"""
import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(X, OUT, stride_x, stride_out, N: tl.constexpr, BLOCK: tl.constexpr):
    """X 的每一行是 [gate(N) | up(N)]，输出 silu(gate) * up。"""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    gate = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + row * stride_x + N + cols, mask=mask, other=0.0).to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate))).to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + row * stride_out + cols, (silu * up).to(OUT.dtype.element_ty), mask=mask)


class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1] // 2
        x2 = x.reshape(-1, 2 * n)
        out = torch.empty(x2.shape[0], n, dtype=x.dtype, device=x.device)
        _silu_and_mul_kernel[(x2.shape[0], triton.cdiv(n, 1024))](
            x2, out, x2.stride(0), out.stride(0), N=n, BLOCK=1024, num_warps=4)
        return out.view(*x.shape[:-1], n)
