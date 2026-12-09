from collections import deque
from .config import Config

from .block_manager import BlockManager
from .sequence import Sequence , SequenceStatus

class Scheduler:

    def __init__(self, config:Config):
        self.max_seqs_num = config.max_seqs_num # 最多同时处理序列的数量(config里写的512)
        self.max_batch_tokens_num = config.max_batch_tokens_num # prefill阶段一次最多处理多少token
        self.eos = config.eos

        #
        self.block_manager = BlockManager(config.kvcache_blocks_num, config.kvcache_block_size)

        # 核心队列（注意是冒号标注，不是等号链式赋值！）
        self.dqwaiting: deque[Sequence] = deque() # 等待队列
        self.dqrunning: deque[Sequence] = deque() # 执行队列

    # 这次请求是否结束
    def is_finished(self):
        return not self.dqwaiting and not self.dqrunning # 返回true就是这一次结束了

    def add(self, seq:Sequence):
        self.dqwaiting.append(seq)

    def preempt(self,seq:Sequence): # 抢占机制
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)

        ## 插队到 Waiting 队列的最前面 (高优先级) appendleft是一个人插队，而extendleft是一组人插队(这样必须颠倒顺序)
        self.dqwaiting.appendleft(seq) 

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 优先做prefill ， prefill做完了再做decode

        sche_seqs = [] # 调度队列
        num_seqs = 0 # 有几个序列
        num_batch_tokens = 0 # 本轮所有选中的序列，总共要处理多少token

        # 只要waiting队列里有请求，且未超过最大限制，就一直循环处理，放入执行任务中
        while self.dqwaiting and num_seqs < self.max_seqs_num:
            seq = self.dqwaiting[0]

            # 序列检查: 加入序列是否超过本批最大处理token 或 空闲块不够分配该序列
            if num_batch_tokens + len(seq) > self.max_batch_tokens_num or not self.block_manager.can_allocate(seq):
                break

            # 正式调度这个序列
            num_seqs += 1
            self.block_manager.allocate(seq) # 分配物理块(block_manager会解决哈希、命中、分配相关问题)
            # 本次 Prefill 实际要算的 Token 数 (len - cached)
            num_batch_tokens += len(seq) - seq.cached_tokens_len 

            seq.status = SequenceStatus.RUNNING # 状态变为running
            # 队列转移
            self.dqwaiting.popleft()
            self.dqrunning.append(seq)
            sche_seqs.append(seq)

        # ★ 如果这一轮选中了任何 Waiting 请求，直接返回！ is_prefill = True 代价：running 里正在 decode 的请求这一轮歇着（等下一轮）——"prefill 优先"的简单性带来的停顿
        if sche_seqs:
            return sche_seqs, True

        # -- decode逻辑 ---   只有没有prefill请求了，才能跳过上面那个return来到decode这里
        # 遍历所有正在running的请求
        while self.dqrunning and num_seqs < self.max_seqs_num: #如果running队列里有seq且处理的seq数不大于限制数
            seq = self.dqrunning.popleft() # 取一个decode请求

            # appendable(seq) 会判断“当前最后一个 token 的 KV 是不是要落在新块上？如果是，显存池里剩下的空闲块（Free Blocks）够不够？”
            while not self.block_manager.appendable(seq):
                # 如果进入这个循环了，说明空闲块不够了(显存不够了)
                if self.dqrunning:
                    # 不得已，把运行队列队尾的请求踢出去
                    self.preempt(self.dqrunning.pop())
                else:  # 只剩我自己还不够,我自己也被踢
                    self.preempt(seq)
                    break

            # 空闲块（显存）够分配
            else:
                num_seqs += 1 # decode这个新任务也要加入队列
                self.block_manager.may_append(seq)
                sche_seqs.append(seq) # 进入调度队列

        assert sche_seqs
        self.dqrunning.extendleft(reversed(sche_seqs))

        return sche_seqs,False # 返回结果，is_prefill = False

     
    # 后处理（engine 三拍第三拍：每轮一次、处理整批；prefill 轮也调）
    def post_process(self, seqs:list[Sequence], token_ids:list[int]) -> None:
        for seq, token_id in zip(seqs, token_ids): #zip(seqs, token_ids)形成了元组
            # decode新生成的token加入sequence
            seq.append_tokens(token_id)

            # 若新生成的token是eos 或 生成token数量已达sequence规定的最大值
            if(not seq.ignore_eos and token_id == self.eos) or seq.completion_tokens_num == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.dqrunning.remove(seq)




