import torch
from torch import nn

class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    """
    这里这个logits就是[B,1024]转置乘[75968,1024]=[B,75968]然后allgather拼成[B,151936]后
    的这个[B,151936]
    """
    # @torch.compile   # E 线优化再加——学习期保持 eager：报错栈 3 行而不是 170 行 fake tensor
    def forward(self, logits:torch.Tensor, temperatures:torch.Tensor):
        # #升 fp32；温度：T<1 分布变尖（T→0 近贪心）、T>1 变平（放飞）。
        # unsqueeze(1)：temps [B]→[B,1] 才能广播除 [B,151936]
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))

        # 所有token_id 是下一个token的概率,一次预测B个序列的下一个token
        probs = torch.softmax(logits, dim=-1) #归一成概率分布 [B,151936]（每行和=1）

        # .exponential_(1):在0-1间取随机数然后取−ln(U)(U为随机数)，注意变成2，不是在0-2间取，只是取值更挤向零
        # −ln(U) = ln(U⁻¹) = ln(1/U)。U∈(0,1) 所以 1/U ≥ 1、ln(1/U) ≥ 0
        noise = torch.empty_like(probs).exponential_(1)
        noise.clamp_min_(1e-10)  # ③ 把最小值钳到 1e-10：防运气爆棚抽到 0 → 除零

        # 每个概率除以自己的噪声，概率大的 token 除完仍容易最大，
        # 但小概率偶尔碰上小噪声也会翻盘——这正是"采样"
        scores = probs / noise 

        sample_tokens = scores.argmax(-1)  # ⑤ 每行最大者的【下标】——下标=词表位置=token id
        return sample_tokens  # ★不写这行返回 None，run 里 .tolist() 当场炸