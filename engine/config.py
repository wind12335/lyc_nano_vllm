from dataclasses import dataclass
import os
from transformers import AutoConfig
# ★ 临时脚手架：仅为让 scheduler.py 的 import 通畅（用了 scheduler 的字段命名）。
# S4 工程化时照 nanovllm/config.py 重写成真 Config：model 路径 / hf_config / gpu_memory_utilization / __post_init__ 校验回填。

@dataclass
class Config:
    #模型路径：可以是 HuggingFace 的 Hub ID（如 Qwen/Qwen3-0.6B），也可以是本地文件夹的绝对路径
    model: str

    # 一次前向最多处理多少token，即一轮 prefill 的 token 预算
    max_batch_tokens_num:int = 16384     

    # 最多并发序列数（prefill + decode）
    max_seqs_num: int = 128            

    # 模型最大上下文长度
    max_model_len: int = 4096

    # GPU 显存占用限制，预先占用 GPU 显存来存放 KV Cache，剩下的 10% 留给 PyTorch 的临时激活值（Activation）开销，防止计算时 OOM
    gpu_memory_utilization: float = 0.9

    # 张量并行度，默认1
    tensor_parallel_size: int = 1

    # 强制使用eager模式，False (默认)则尝试使用CUDA Graph技术来加速 Decode 阶段（录制计算图，减少 CPU 启动 GPU Kernel 的开销）
    enforce_eager: bool = False

    # huggingface 配置，初始化时它是 None，但在 __post_init__ 里会被填充。
    # 它包含了模型具体的架构细节（如有多少层、隐藏层维度是多少、头数是多少），供 ModelRunner 构建模型网络使用
    hf_config: AutoConfig | None = None

    eos: int = -1                      # 结束符 id（真实版由 tokenizer 注入）

    # kv_cache块大小，默认一个块最多存256token
    kvcache_block_size: int = 256

     # KV 池块数（真实版由 ModelRunner 摸显存回填），这里10只是用来占位的
    kvcache_blocks_num: int = 10      

    def __post_init__(self): #Config(...) 初始化完成后，Python 会自动调用这个方法。通常用来做参数校验和进一步的初始化
        # 模型路径的目录是否存在
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0 # 块大小必须是256的倍数
        assert 1<= self.tensor_parallel_size<= 8 # 并行度最大8

        #调用 HuggingFace 的接口，读取模型文件夹下的 config.json 文件（就是我们本地的models/config.json），
        # 解析出模型结构参数，存入 self.hf_config
        self.hf_config = AutoConfig.from_pretrained(self.model) 

        # 用户可能把最大上下文长度写 max_model_len = 100000。但如果模型本身的 config.json 里写着只支持 2048（max_position_embeddings），则这里取最小值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

        # 确保吞吐量限制至少能容纳一个最长的请求
        # 设想 max_batch_tokens_num=2048 而 max_model_len=4096（违反 assert 的配置）：
        # 来了一条 3000 token 的合法请求（≤4096，完全在模型能力内）——空车检查 0 + 3000 > 2048 → break → 永远上不了车
        assert self.max_batch_tokens_num >= self.max_model_len