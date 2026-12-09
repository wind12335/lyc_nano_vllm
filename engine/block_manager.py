from collections import deque
import xxhash
import numpy as np
from .sequence import Sequence

# 分配的块的数据结构类
class Block:
    def __init__(self,block_id):
        self.block_id = block_id # 块的唯一标识符
        self.count_ref = 0 # 引用计数器，表示有多少 Sequence 正在使用这个物理块
        self.hash = -1  #这个块里存储的 Token 内容的指纹。
        self.token_ids = [] #这个物理块里实际存放的 Token ID 列表

    def update(self, hash:int , token_ids:list[int]):
        self.hash = hash #计算好的哈希值（指纹）存入 Block 对象
        self.token_ids = token_ids #块里实际包含的 Token 列表存下来

    def reset(self):
        self.count_ref = 1 #调用 reset 意味着这个块刚刚被分配给了一个新的请求（Sequence）。所以引用计数初始化为 1
        self.hash = -1 #哈希值重置为无效值（-1） 旧的指纹作废
        self.token_ids = [] #清空旧的 Token 列表

# 用于处理序列与块管理相关的类
class BlockManager:
    def __init__ (self, blocks_nums:int ,block_size:int ):
        self.block_size = block_size #每个块能放的token数量（Sequence写的时256）
        self.blocks : list[Block] = [Block(i) for i in range(blocks_nums)] # 一次性创建所有 Block 对象。比如 num_blocks=100，这里就生成 100 个 Block 实例。
        self.hash_to_block_id : dict[int,int] = dict() #哈希索引,相当于一本记录册，一个blcok放满token，就有对应的哈希指纹
        self.free_block_ids : deque[int] = deque(range(blocks_nums))  #空闲块池 使用 deque (双端队列) 存储所有没被使用的块 ID。
        self.used_block_ids : set[int] = set() #已用块集合

    @classmethod   # 这里开头的cls其实就是类本身，类似self的习惯
    def compute_hash(cls,token_ids : list[int] , prefix: int = -1):
        h = xxhash.xxh64() # 1. 创建哈希生成器 这里用了 xxhash (xxh64)，这是一种非加密型哈希算法。特点：速度极快！比 MD5 或 SHA 快得多，非常适合这种高频调用的场景。

        # 2. 链接前缀 (Chaining) 如果这个块不是第一个块 (prefix != -1)，我们要把“上一个块的哈希值”也加进来一起算。
        # 为什么？因为 "A -> B" 和 "C -> B" 是不同的语义。 哪怕 B 的内容一样，如果前文不同，这个块也不能混用。
        # 推论：第 i 块的指纹 = 从头到第 i 块整条前缀的摘要——第 i 块命中 ⇒ 前 i 块全部相同，这就是"前缀缓存"而非"任意块缓存"的原因
        if prefix != -1:
            # 8= 用几个字节装：指纹是 xxh64 吐的 64 位整数，64 位 ÷ 8 = 8 字节，不多不少
            # "little" = 字节序（endianness）：多字节整数拆成字节后先放谁。little = 低位字节在前（0x01020304 → 04 03 02 01），big = 高位在前（→ 01 02 03 04）
            h.update(prefix.to_bytes(8, "little"))

        # 3. 加上当前内容 把当前的 token_ids 列表转成 numpy 数组再转成字节流，喂给哈希函数。
        h.update(np.array(token_ids).tobytes())
        return h.intdigest() # 4. 生成最终指纹
 
    # 为这段序列分配块  block_id不是block_manager说的算，是scheduler.py说的算
    def _allocate_block(self,block_id:int) -> Block:
        block = self.blocks[block_id]
        assert block.count_ref == 0  # 2. 安全检查：确保这个块真的是空的
        block.reset() # 把 ref_count 设为 1，清空旧数据

        # 块分配完，从空闲池移除，加入used池
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)

        return self.blocks[block_id]

    # 用完了回收块
    def _deallocate_block(self,block_id : int):
        assert self.blocks[block_id].count_ref == 0  # 是否没有序列用了
        # 从used池移除，加入空闲池
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)
        # 注意，只是从一个池移到另外一个池，对应的哈希没删掉

    # 判断是否能分配
    def can_allocate(self,seq: Sequence) -> bool:
        #  剩余空闲块是否分配给这个序列
        return len(self.free_block_ids) >= seq.block_num

    # prefill 专用：分配块检查，按条件执行
    def allocate(self, seq: Sequence):
        assert not seq.block_table # 检查是否真的没分配过块
        h = -1 # 初始哈希值 (链头)
        cache_miss = False # 缓存未命中标志：一旦断了，后面全都要新开

        for i in range(seq.block_num): #遍历每一个逻辑块
            token_ids = seq.block(i)

            # 生成哈希，注：序列能放满一个块才分配哈希
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            # 去“老客户名册”里查查这个指纹有没有对应的物理房间，没有就返回-1
            block_id = self.hash_to_block_id.get(h, -1) 

            # 1.未命中
            if block_id == -1  or self.blocks[block_id].token_ids != token_ids: #两个条件算“未命中”：1.block_id==-1: 名册里没查到  2.内容不匹配:查到了但内容不对(哈希冲突防御)
                cache_miss = True 
            if cache_miss:
                block_id = self.free_block_ids[0] # 取空闲块的第一个
                block = self._allocate_block(block_id) # 分配块
            #2.缓存命中 (Cache Hit!) 这段token之前已经有其他序列使用了 —— 省显存时刻
            else: 
                seq.cached_tokens_len += self.block_size
                 #2.1 这个物理块有人用了
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.count_ref += 1 # 引用计数 +1，和别人共用同一个物理块（不花新显存）。两条 seq 的 block_table 写的是同一个 block_id

                else: #2.2 虽然物理块之前已经有其他序列使用了，但此刻没人用，在free_block_ids里面
                    block = self._allocate_block(block_id) # 重新分配这个块

            if h != -1: #如果生成了有效的哈希，就把这个块的信息更新进名册，方便后来人复用
                block.update(h,token_ids)
                self.hash_to_block_id[h] = block_id # 物理块的指纹登记在名册里
            
            seq.block_table.append(block_id) #★ 最重要的一步：把物理块放进Sequence块表

    # 回收块检查
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):  # 倒叙查块表
            block = self.blocks[block_id]
            block.count_ref -= 1  
            if block.count_ref == 0:  #引用=0则直接释放
                self._deallocate_block(block_id)

        # sequence中的块全部回收后收尾
        seq.cached_tokens_len = 0 # 回收后清零，避免误用
        seq.block_table.clear() # 清空块表，避免误用

    # decode专用：要不要为这个序列分配新块？
    def appendable(self, seq:Sequence) -> bool:
        # 本轮要算 KV 的那个 token（账本最后一个，上轮刚 append 的）恰好落在新块的偏移 0 上——它是这个新块的第一个住户，而块表里还没有能装它的块 → 必须开新块
        # 现有空闲块是否至少有1个，如果有就说明能分配新快，返回true，否则false
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # decode专用:每次新生成token后判断一次
    def may_append(self,seq:Sequence):
        block_table = seq.block_table
        seq_last_block =  self.blocks[block_table[-1]] # 取出seq块表中最后一个块对应的物理块

        # --- 分支 1: 刚跨入新块 (New Block Needed) ---
        if len(seq) % self.block_size == 1:
            assert seq_last_block.hash != -1 # "最后一个块必须是满的，才能开新块"

            # 分配新块
            block_id = self.free_block_ids[0] # 取空闲块的第一个
            self._allocate_block(block_id) # 分配块
            seq.block_table.append(block_id) #★ 最重要的一步：把物理块放进Sequence块表

        # --- 分支 2: 当前块刚被新生成的token填满 ---
        elif len(seq) % self.block_size ==0 :
            assert seq_last_block.hash == -1 # 块刚满，还没分配哈希

            # 归档，分配哈希
            token_ids = seq.block(seq.block_num - 1) # 取出最后一个逻辑块的token列表

            prefix = self.blocks[block_table[-2]].hash if seq.block_num > 1 else -1 # 如果有前一个块，就取它的哈希作为前缀；否则前缀为-1
            h = self.compute_hash(token_ids, prefix) # 计算哈希
            seq_last_block.update(h, token_ids) # 更新物理块的哈希和token列表
            self.hash_to_block_id[h] = seq_last_block.block_id # 物理块的指纹登记在名册里

        # --- 分支 3: 还在当前块中间 (Normal Append) ---
        else:
            assert seq_last_block.hash == -1 # 还没满，所以不能有哈希



    


