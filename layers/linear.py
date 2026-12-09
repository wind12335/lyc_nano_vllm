import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator

class LinearBase(nn.Module):

    def __init__(self, input_size:int, output_size: int, bias:bool = False, 
                 tp_dim:int | None = None):
                 #切哪个维：0=W 的行(输出维)，1=W 的列(输入维)，None=不切(仅 Replicated 用)
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank() #本卡编号 0..tp_size-1（spawn 时 NCCL 组已建好，⑨ 四通道之"张量通道"）
        self.tp_size = dist.get_world_size() #卡数。TP=1 时 rank=0/size=1，下面一切切分自动退化为全量
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader #这里self.weight_loader随子类变化而变化
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader    
        else:
            self.register_parameter("bias", None)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        raise NotImplementedError #基类不许直接用——逼子类给实现（Python 惯用法，类似 C++ 纯虚函数）

class ReplicatedLinear(LinearBase):
    def __init__(self, input_size:int, output_size: int,  bias: bool = False,):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight) #整块直拷 = default_weight_loader 同款（layernorm 走的就是那种）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight, self.bias) #y = x·Wᵀ(+b)
        

class ColumnParallelLinear(LinearBase): #列并行，行切
    def __init__(self, input_size:int, output_size:int, bias:bool = False):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size,tp_size), bias, 0)
        # 每卡参数自动是 [out/tp, in]；tp_dim=0 登记切行
    
    def weight_loader(self, param:nn.Parameter, loaded_weight:torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size

        # narrow函数：第 dim 维取 [start, start+length) 这一段，视图不拷贝：#narrow(维,起始地址,切取长度)
        # 切行：t.narrow(0, 1, 2)≡t[1:3, :]   切列：t.narrow(1, 2, 3)≡t[:, 2:5]
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param.copy_(loaded_weight)
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

class MergedColumnParallelLinear(ColumnParallelLinear): # ★必须继承 Column：tp_dim=0 由它传（直继承 LinearBase 会 tp_dim=None，装载 narrow 当场崩）
    # output_size是两块，所以是列表
    def __init__(self, input_size:int, output_sizes:list[int], bias:bool = False):

        self.output_sizes = output_sizes #先存起来（:89 weight_loader 算偏移要用）再 super()
        #sum([3072,3072])=6144 总输出维 → 父类再除卡数
        super().__init__(input_size , sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        #第三参 shard_id（0=gate / 1=up）就是 qwen3.py:190-191 映射表里那个 0/1

        param_data = param.data
        # shard_id=0 → sum([])=0；shard_id=1 → sum([3072])=3072，TP=2 时 3072//2=1536
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size #本卡在块内的份额：3072//2=1536 行
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)

        # [3072, 1024] ──chunk(2, dim=0)──▶ [[1536, 1024], [1536, 1024]]  
        # 其中[tp_rank] rank0 取第 0 个   rank1 取第 1 个
        # loaded_weight存的要么是gate，要么是up
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)

class QKVParallelLinear(ColumnParallelLinear):
    def __init__(self, hidden_size: int, head_size: int,
            total_num_heads: int, #全局 q 头数（0.6B=16，注意是 total：本卡头数要再除卡数）
            total_num_kv_heads: int | None = None,
            bias: bool = False,
        ):
            tp_size = dist.get_world_size()
            total_num_kv_heads = total_num_kv_heads or total_num_heads #or 兜底：没传 kv 头数=MHA（q 头=kv 头）；
            # 传了且更小 = GQA（0.6B：16 q / 8 kv，一份 kv 伺候 2 个 q 头——省 kv cache 一半）
            self.head_size = head_size
            self.num_heads = divide(total_num_heads, tp_size) #本卡 q 头数：16//2=8（TP=2）
            self.num_kv_heads = divide(total_num_kv_heads, tp_size) #本卡 kv 头数：8//2=4
            output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size #总输出维：
            # 0.6B (16+2×8)×128 = 4096 = q 2048 + k 1024 + v 1024（qkv 三段拼在同一行方向上）
            super().__init__(hidden_size, output_size, bias) #进父类再除卡数 → 每卡 [(8+2×4)×128,1024]=[2048,1024]

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
            #shard_id 是 "q"/"k"/"v"（qwen3.py:187-189 映射表）。GQA 下三段不等长，不能像 Merged 那样均分，
           
            # 0.6B/TP=1 则退化为 q 2048、k 1024、v 1024（全局即本卡）
            param_data = param.data
            assert loaded_shard_id in ["q", "k", "v"]
            if loaded_shard_id == "q": #q 段永远在最前
                shard_size = self.num_heads * self.head_size #TP=2 8B：16×128=2048 行
                shard_offset = 0
            elif loaded_shard_id == "k": #k 段紧跟 q 段之后
                shard_size = self.num_kv_heads * self.head_size #4×128=512 行
                shard_offset = self.num_heads * self.head_size #2048
            else: #v 段垫底
                shard_size = self.num_kv_heads * self.head_size #512
                shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size #2048+512=2560
            param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size) #param 里的段内靶区（第一层：段）

            # loaded_weight存的可能是Q 可能是K 可能是V
            loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank] #第二层：段内再切卡。
            # TP=2 下 rank0 拿全局前半头的 q（头 0-15），rank1 拿头 16-31——"按头切"保证每卡的 q/k/v 头组完整配对
            param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    #按 W 的列（输入维）切：每卡 [out, in/tp]，配"列行配对"的第二棒——上一站 ColumnParallel 已把 x 切好

    def __init__(self, input_size: int, output_size: int, bias: bool = False,):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1) #input 除卡数，tp_dim=1 切列。
    # 0.6B o_proj 全局 [1024,2048]，TP=2 每卡 [1024,1024]——正好吃下本卡 8 个 q 头 attention 输出的 1024 维

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        #与 Column 的 weight_loader 逐字相同，唯一区别是 self.tp_dim=1——切第 1 维（列）而非第 0 维（行）：
        # checkpoint [1024,2048] 取左半/右半列，rank0 拿头 0-7 对应的输入列
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #x [M, in/tp]（每卡只有自己那段）→ y [M, out] 是"部分和"：只累加了全部 in 的一半
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None) #偏置只在 rank0 加——
        # 否则下面 all_reduce 求和后偏置被加了 tp_size 次（8 卡=8 倍 bias，静默出错）
        if self.tp_size > 1:
            dist.all_reduce(y) #部分和相加=完整 y（all_reduce：组内每卡同位置相加，结果每卡都有）。
        # 这就是"列行配对省通信"的那一次通信：qkv(切)→attn→o_proj(切)→AR，两次 GEMM 只此一回
        return y