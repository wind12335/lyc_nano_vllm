from copy import copy
from enum import Enum , auto
from itertools import count
from lyc_nanovllm.user.sampling_params import SamplingParams  # 之后会写

class SequenceStatus(Enum):
    # auto():自动分配数值 如果不使用 auto()，你必须手动给每个状态指定一个具体的值，使用 auto()会自动填上这些值（通常是从 1 开始递增的整数），就不需要关心具体的数字是几了
    WAITING = auto() # 自动变成 1
    RUNNING = auto()  # 自动变成 2
    FINISHED = auto()  # 自动变成 3

class Sequence:
    block_size = 256 # 一个块能装多少token 硬编码

    counter = count() # 发号机：itertools.count() 造的无限惰性迭代器，从 0 开始、只进不退、next 问一次吐一个数（for 循环底层用的就是 next）。

    def __init__ (self, token_ids: list[int], sampling_params = SamplingParams()):
        # token_ids: list[int]存的序列："你好啊"  ──tokenizer.encode──▶  [14805, 108386, 10236] 

        self.id_seq = next(Sequence.counter) # next(发号机) = 按一下出号键：吐出当前号、内部指针+1——一行顶"读旧值+写新值"两行（行为=数据库自增主键）。
        self.status = SequenceStatus.WAITING # 出生WAITING（scheduler上车改 RUNNING、结束时改FINISHED；is_finished 属性读的就是它）

        # 真正和序列相关的
        self.token_ids = copy(token_ids) # 初始化时，此时只有 Prompt Tokens。copy() 浅拷贝一份：外面那个列表之后被改动也牵连不到这里
        self.last_token = self.token_ids[-1] # 实时记录自己序列最后一个字，用于生成

        self.tokens_len = len(self.token_ids) # 总长度 (Prompt + Output)
        self.prompt_tokens_len = len(token_ids) # 用户发来的Prompt 长度 (固定)
        self.cached_tokens_len = 0 # 核心：已经缓存的 Token 数

        self.block_table = [] # 这是一个整数列表，例如 [102, 58, 7]。含义：它记录了逻辑块到物理块的映射。如：逻辑块0 -> 物理显存块102    逻辑块1 -> 物理显存块58    逻辑块2 -> 物理显存块7

        # 采样参数
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens  #decode最多生成多少token
        self.ignore_eos = sampling_params.ignore_eos


    def __len__(self):
        return self.tokens_len #llm_engine里的len(seq) 实际上就是去调用了 Sequence 类里的 __len__ 方法，拿回了 self.tokens_len

    def __getitem__(self, key):
        return self.token_ids[key] #定义当使用中括号[]对对象进行索引或切片时应该返回什么。如果不写它：调用 seq[0]或seq[1:5]会报错，提示对象不可下标（not subscriptable）。
            # 写了它之后：它让 Sequence 对象伪装成了一个列表。你可以直接把它当成存放 Token ID 的列表来用

    @property
    def is_finished(self): #这个序列是否处理完毕
        return self.status == SequenceStatus.FINISHED # llm_engine 的 outputs 筛选时用这个，判断这个序列是否已经处理完毕

    @property
    def completion_tokens_num(self): #获取decode阶段新生成的token数量
        return self.tokens_len - self.prompt_tokens_len 

    @property
    def prompt_tokens_id(self): #获取Prompt阶段的token列表
        return self.token_ids[:self.prompt_tokens_len] 

    @property
    def completion_token_ids(self): #获取decode阶段新生成的token id
        return self.token_ids[self.prompt_tokens_len:]

    @property
    def block_fulluse_num(self): # 返回这条序列结束后有多少**完整**block可复用
        return self.cached_tokens_len // self.block_size

    @property
    def block_num(self): # 返回这条序列总共需要占用多少block（不管满不满）
        return (self.tokens_len + self.block_size - 1) // self.block_size

    @property
    def last_block_tokens_num(self): # 返回这条序列最后一个block实际有多少token
        return self.tokens_len - self.block_size * (self.block_num - 1)

    def block(self, i): # 返回第i个block的token列表
        if i < 0 or i >= self.block_num:
            raise IndexError(f"Block index {i} out of range for sequence with {self.block_num} blocks.")
        return self.token_ids[i * self.block_size:(i + 1) * self.block_size]

    def append_tokens(self, new_token_id:int): # 追加新生成的token到序列中(decode阶段)
        self.token_ids.append(new_token_id)
        self.last_token = new_token_id
        self.tokens_len += 1

    def __getstate__(self): # 修改pickle.dump()默认打包的内容,返回的还是个state元组
        return (self.tokens_len, self.prompt_tokens_len, self.cached_tokens_len, self.block_table,
                self.token_ids if self.completion_tokens_num == 0 else self.last_token)
        # 前 4 个永远寄：num_tokens, num_prompt_tokens, num_cached_tokens, block_table
        # prefill → (num_tokens, num_prompt_tokens, num_cached_tokens, block_table, token_ids 完整列表)
        # decode  → (num_tokens, num_prompt_tokens, num_cached_tokens, block_table, last_token 一个 int)

    def __setstate__(self, state): # 修改pickle.load()默认解包的内容
        # 取出元组里除了最后一个元素之外的所有东西（即前4个）
        self.tokens_len, self.prompt_tokens_len, self.cached_tokens_len, self.block_table = state[:-1]
        if self.completion_tokens_num == 0:
            self.token_ids = state[-1]  # prefill阶段返回整个token
        else: 
            self.last_token = state[-1] #decode阶段只返回last_token，llm_engine的outputs里只需要最后一个token就够了，前面的token都在KV Cache里了
                

        