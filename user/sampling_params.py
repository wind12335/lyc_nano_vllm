from dataclasses import dataclass

@dataclass
class SamplingParams:
    temperature:float = 1.0 #sampler.py用于生成个logits
    max_tokens: int = 64  #本条请求最多"生成"多少个新 token（不是 prompt 长度上限！）——Sequence 读的就是这个名字
    ignore_eos: bool = False   #True = 永不因 EOS 结束符停止生成

    def __post_init__(self):
        assert self.temperature > 1e-10, "禁止贪婪采样greedy sampling"