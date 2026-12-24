"""RMSNorm —— Triton 融合版（优化步骤 1）。

原版的实现是一串 PyTorch 运算符（升 fp32 → 平方 → 求均值 → rsqrt → 乘 → 转回 bf16 → 乘 weight），
带残差时再加一次加法和一次类型转换。后来给它加了 @torch.compile。

为什么换成手写 Triton：
  在这台机器上实测（bench/launch_cost.py），一次 torch.compile 调用在 CPU 侧要 213 µs，
  一次 Triton launch 只要 21 µs。decode 是 CPU 受限的，每个 decode 步要调 57 次 RMSNorm，
  光调用开销就差了 11 ms/步。
  手写版把"残差相加 + 归一化"做成一个 kernel，数值流程和原版的 eager 写法保持一致。

接口和原版相同：forward(x) 返回归一化结果；forward(x, residual) 返回 (归一化结果, 新的残差)。
区别只有一处：新的残差直接写回传入的 residual 张量（原版是新开一个张量）。
"""
import torch
from torch import nn
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(X, W, OUT, stride_x, stride_out, eps,
                     N: tl.constexpr, BLOCK: tl.constexpr):
    """每个 program 处理一行：y = x / sqrt(mean(x^2) + eps) * w"""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.math.rsqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    # 和原版一致：先转回 bf16，再乘 weight
    y = (y.to(OUT.dtype.element_ty).to(tl.float32) * w).to(OUT.dtype.element_ty)
    tl.store(OUT + row * stride_out + cols, y, mask=mask)


@triton.jit
def _fused_add_rms_norm_kernel(X, RES, W, OUT, stride_x, stride_res, stride_out, eps,
                               N: tl.constexpr, BLOCK: tl.constexpr):
    """每个 program 处理一行：s = x + residual；y = s / sqrt(mean(s^2) + eps) * w。s 原地写回 RES。"""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    tl.store(RES + row * stride_res + cols, s.to(RES.dtype.element_ty), mask=mask)   # 新的残差
    var = tl.sum(s * s, axis=0) / N
    y = s * tl.math.rsqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    y = (y.to(OUT.dtype.element_ty).to(tl.float32) * w).to(OUT.dtype.element_ty)
    tl.store(OUT + row * stride_out + cols, y, mask=mask)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        shape = x.shape
        n = shape[-1]
        x2 = x.reshape(-1, n)
        out = torch.empty_like(x2)
        block = triton.next_power_of_2(n)
        assert x.stride(-1) == 1 and n & (n - 1) == 0, "最后一维要连续，长度得是 2 的幂"
        if residual is None:
            _rms_norm_kernel[(x2.shape[0],)](x2, self.weight, out, x2.stride(0), out.stride(0), self.eps,
                                             N=n, BLOCK=block, num_warps=4)
            return out.view(shape)
        # 用 view 而不是 reshape：新的残差是原地写回 residual 的，如果 reshape 拷贝了一份，写进去的就是副本，外面的 residual 没变。
        # view 在不能视图的时候会直接报错，不会静默出错。
        res2 = residual.view(-1, n)
        assert res2.stride(-1) == 1
        _fused_add_rms_norm_kernel[(x2.shape[0],)](x2, res2, self.weight, out,
                                                   x2.stride(0), res2.stride(0), out.stride(0), self.eps,
                                                   N=n, BLOCK=block, num_warps=4)
        return out.view(shape), residual
