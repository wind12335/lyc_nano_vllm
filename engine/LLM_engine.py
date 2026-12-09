
import atexit #??
from dataclasses import fields
from time import perf_counter #高精度计时器，用于计算吞吐量（Tokens/s）
from tqdm.auto import tqdm #进度条库，用于在 generate 时显示进度
from  transformers import AutoTokenizer
import torch.multiprocessing as mp

from lyc_nanovllm.engine.config import Config # 配置
from lyc_nanovllm.engine.sequence import Sequence # 序列
from lyc_nanovllm.engine.scheduler import Scheduler # 调度器
from lyc_nanovllm.engine.model_runner import ModelRunner # 执行器
from lyc_nanovllm.user.sampling_params import SamplingParams
class LLMEngine:
    def __init__(self, model, **kwargs):
        #配置参数过滤与初始化，得到的{'max_num_seqs', 'gpu_memory_utilization', 'tensor_parallel_size', ...}
        config_fields= {field.name for field in fields(Config)}
        

        # config_fields = {'model', 'max_seqs_num', 'eos', ...}     ← 名字白名单：纯字符串集合，无值
        # kwargs= {'max_seqs_num': 64, '乱来参数': 123, ...}  ← 用户传的键值对（调用方来的）

        # config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
                        # └k:v────────────┘└──── 逐个取出键值对 ────┘└── 海关检查：只查名字 ──┘
        # 逐键判决：'max_seqs_num' 认识 → 收下 | '乱来参数' 不认识 → 整个 (k,v) 扔掉
        config_kwargs = {k:v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        self.ps = [] #存储子进程对象
        self.events = [] #存储进程间同步的Event对象
        ctx = mp.get_context("spawn")

        # 循环启动 Rank 1 到 Rank N-1 的子进程
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()

            # target=ModelRunner: 子进程直接运行 ModelRunner 类
            # args=(config, i, event): 传入配置、当前进程的 Rank (编号)、同步事件
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        self.model_runner = ModelRunner(config, 0, self.events)
        # use_fast：点名要 Rust 快版分词器（新版 transformers 默认已经是 fast 了，这个参数属于保险拴）
        # AutoTokenizer.from_pretrained会读tokenizer.json、vocab.json以及merges.txt这些
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        # ★ 顺序不能倒：必须先 :45 ModelRunner（其构造内回填 config.num_kvcache_blocks），
        # 再这里 Scheduler（内部 new BlockManager 要用这个真值）——倒了 BlockManager 会拿到 -1
        self.scheduler = Scheduler(config)

        atexit.register(self.exit) 
    def exit(self):
        self.model_runner.call("exit") # 发送指令给 ModelRunner，让它通知所有子进程退出循环
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt:str|list[int], sampling_params: SamplingParams):
        # 输入文本先encode
        if isinstance(prompt, str): #isinstance(x, 类型) 类型检查函数：“x 是不是这个类型的实例”
            #encode(str) → list[int]（token id 列表，长度=该 prompt 的 token 数）
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # 1.调度：询问调度器：下一轮我该跑哪些 Sequence？是做 Prefill 还是 Decode？
        seqs, is_prefill = self.scheduler.schedule()

        # 2.执行模型： 调用 ModelRunner 在 GPU 上执行模型，返回每个 Sequence 生成的下一个 Token 的 ID
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 3.后处理：将生成的 Token 追加到 Sequence 中 检查是否遇到 EOS 或达到最大长度，如果是，将 Sequence 标记为 FINISHED 并释放资源
        self.scheduler.post_process(seqs, token_ids)

        # 4.收集输出：收集输出 筛选出刚刚完成 (FINISHED) 的 Sequence，提取其结果 seq.completion_token_ids 指的是模型新生成的那部分 Token 的 ID（不包含 Prompt 的 ID）
        # seq.seq_id 序列请求编号（发号机的整数），seq.completion_token_ids 模型新生成的那部分token_id
        outputs = [(seq.id_seq, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        #            ↑ 你 A 线起的名是 id_seq（参考是 seq_id）——改名涟漪最后一击

        # 5. 计算吞吐量统计数据（纯统计，不参与任何调度/计算）
        # 消费点在 generate 的 :131-134：num_tokens>0 → prefill 吞吐 = num_tokens/Δt；否则 decode 吞吐 = -num_tokens/Δt（负负得正 = B）
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)

        return outputs, num_tokens

    def is_finished(self):
        # 检查调度器里是否还有东西 只要 Waiting 队列或 Running 队列不为空，就说明还没干完活
        return self.scheduler.is_finished()

    def generate(self, 
                 prompts:list[str] | list[list[int]], #prompts：文本["你好", "你是谁"] 或 已分好词的Token ID：[[101, 234], [101, 567]]
                 sampling_params: SamplingParams | list[SamplingParams], #可以是一个单独的 SamplingParams 对象，也可以是一个装满 SamplingParams 对象的列表
                 # 想用同一套参数（比如温度都是 0.7）跑 100 个 Prompt则只需要传一个 SamplingParams 对象，若第1个想用温度 0.1（严谨），第2个想用温度 0.9（发散）就可以传一个包含两个不同参数对象的列表 [param1, param2
                 use_tqdm: bool = True,
                )-> list[str]:
        if use_tqdm: # 初始化进度条
            #tqdm:生成中:  50%|█████     | 10/20 [00:00<00:00, 98.23it/s, Decode=127tok/s]
                    # ↑     ↑     ↑        ↑        ↑    ↑         ↑              ↑
                    # desc 百分比 条本体   n/total  已用<预计剩余   实测速率  set_postfix 挂的尾巴
                    #                                           （自动估的）   （llm_engine 的吞吐统计在这）
            pbar = tqdm(total=len(prompts), desc="生成中", dynamic_ncols=True)

        # 参数对齐：如果只给了SamplingParams而不是list[SamplingParams]，就复制给所有 Prompt
        if not isinstance(sampling_params, list):
            #传进来的sampling_params是SP，prompts有3个，则生成一个新的列表：[SP, SP, SP]
            sampling_params = [sampling_params] * len(prompts)

        #  1. 将所有请求加入调度器
        for prompt, sp  in zip(prompts, sampling_params):
            self.add_request(prompt, sp) 
        outputs = {} # 承接 {(0，completion_tokens_id),(1tokens_id)}
        prefill_throughput = decode_throughput = 0.

        # 2.循环直到所有请求完成
        while not self.is_finished():
            t = perf_counter() 

            # ★ 核心调用：执行一步推理
            step_outputs, num_tokens = self.step()

            if use_tqdm:
                # 利用 num_tokens 的正负号判断是 Prefill 还是 Decode
                if num_tokens > 0 : #prefill
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else :
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "prefill 预填充阶段":f"{int(prefill_throughput)}tok/s",
                    "decode 生成阶段":f"{int(decode_throughput)}tok/s",
                })  

            # 收集这一步完成的请求的结果
            for seq_id, token_ids in step_outputs:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1) # 每完成一个请求，进度条 +1

        # 3. 整理结果并解码
        # 按 seq_id 排序确保输出顺序与输入顺序一致
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 将 token ids 解码，变回真正的文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]

        if use_tqdm:
            pbar.close()
        return outputs


