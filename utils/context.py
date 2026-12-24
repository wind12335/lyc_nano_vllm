from dataclasses import dataclass
import torch

# source ~/.venv/bin/activate
#
# ============================ 契约备忘：block_tables 与 slot_mapping ============================
# 例：batch 两条序列 —— A 有 513 token，block_table=[102,58,7]；B 有 512 token，block_table=[25,66]
#
# block_tables（读池用，per 序列、块粒度，短行补 -1 凑矩形）:
#     [[102, 58,  7 ],
#      [25,  66,  -1]]                  # [B=2, max_blocks=3] int32；补 -1 不补 0（0 是合法块号）
#     一个物理块号在 28 层 × (K池+V池) 共 56 个 [num_blocks,256,8,128] 池里管同一层"楼"；
#     一个房间 = 一个 token 的 K（或 V）：8头×128维 拍平 1024 个数
#
# slot_mapping（写池用，per token、行粒度，一维平坦，第 i 个元素 = 拼龙第 i 个 token 的 KV 去向）:
#     slot = 块号×256 + 块内偏移   （池摊平成 [num_blocks×256, 1024] 后的全局行号）
#     A: [102×256..+255, 58×256..+255, 7×256]        # 尾块只 1 个 token → 只 1 个 slot（B 尾块满 → 整段 256）
#     = [26112..26367, 14848..15103, 1792, 6400..6655, 16896..17151]   # A 段接 B 段，长度 = 513+512 = 1025
#     长度 = 本轮前向 token 总数（prefill: Σ新算 token，上限 max_num_batched_tokens；decode: =B，每条 1 个
#            slot = 尾块×256 + 已占位 − 1）
#     ⚠ 尾块段长 = last_block_num_tokens，不能写满 256——后面的房间可能属于别的序列，写满 = 踩别人 KV
#     ⚠ 每步由本批各序列的 block_table 现算生成，无状态；有前缀缓存时跳过已缓存块
# ==============================================================================================

@dataclass
class Context:
    prefill_is : bool = False
    pf_seqlens_q : torch.Tensor | None = None #B+1 个元素、开头必带 0：[0, 256, 512, 1024]（3个序列长度分别为256、256、512）
    pf_seqlens_k : torch.Tensor | None = None #同上
    # ---- max_seqlen_q / max_seqlen_k：同一次循环算出，"工作量 vs 视野" ----
    #   seqlen_q = len(seq) − num_cached_tokens  ← 本轮真正过网络的 token 数（缓存命中的不喂了，q 行随之减少）
    #   seqlen_k = len(seq)                      ← attention 要看的全文长度（缓存段从池里读，照样要看）
    #   无缓存时两者相等；有缓存时分道扬镳，两个 max 可能来自不同序列：
    #     例 A 513 tok 前 256 命中 → q=257, k=513；B 512 tok 全未命中 → q=512, k=512
    #        → max_seqlen_q = 512（来自 B！），max_seqlen_k = 513（来自 A）
    #   q 波动规律：缓存只吸收整块（满 256 才归档，不满的零头块永不缓存）→ num_cached_tokens 只能是 256 的倍数
    #     → 513（256+256+1）这种带零头的长度，纯复制上一条也只命中 512、q 剩 1（剩的是零头 token）
    #     → 但 len 恰为 256 整数倍（如 512=满块+满块）时理论上可全命中、q=0：nano-vllm 未处理这个边界
    #       （该序列贡献空输入；embed_head 按 cu_seqlens_q[1:]−1 取"最后一行"会串到前一条的行 → 静默取错 logits；
    #        整批全命中则空张量进 forward 直接崩）。生产框架须特判：至少强制重算最后一个 token
    #   范围：仅对本 prefill 批有效，批换了照样重算（无跨步记忆）；decode 不设这两个字段
    #     （decode 时 q 恒为 1，"每条看多深"由 context_len 逐条接管）
    #   用途：flash kernel 的分块/并行度提示，报大浪费报小崩，但不影响数学结果（真边界在 pf_seqlens_*）；
    #     手搓 SDPA 版用不到，保留是为了接口对齐 nano-vllm、E 阶段换真 kernel 时直接可用
    max_seqlen_q : int  = 0
    max_seqlen_k : int  = 0
    slot_mapping : torch.Tensor | None = None # 写池散射表：每个 token 的全局房号（详见文件头契约备忘）
    context_len : torch.Tensor | None = None #B 个元素、每条序列的长度：[256,256,512]（3个序列长度分别为256、256、512）
    block_tables: torch.Tensor | None = None #B×max_blocks 矩阵、每条序列的块号表（详见文件头契约备忘）

    # ---- 优化步骤 4 新增：上面两个 pf_seqlens 的"Python 列表版"，由 prepare_prefill 在把列表拷上 GPU 之前顺手存下来 ----
    # 原版每层都要 context.pf_seqlens_q.tolist()：这是一次 GPU→CPU 同步，一个 prefill 步要做 28 层 × 2 次 = 56 次，
    # 每次 CPU 都得停下来等 GPU 把前面的 kernel 跑完。其实这两个值 CPU 本来就有，没必要再去 GPU 上取。
    pf_seqlens_q_list: list | None = None
    pf_seqlens_k_list: list | None = None

_THECONTEXT = Context()


def get_context():
    return _THECONTEXT

def set_context(prefill_is, pf_seqlens_q=None, pf_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_len=None, block_tables=None,
                pf_seqlens_q_list=None, pf_seqlens_k_list=None):
    global _THECONTEXT
    _THECONTEXT = Context(prefill_is, pf_seqlens_q, pf_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_len, block_tables,
                          pf_seqlens_q_list=pf_seqlens_q_list, pf_seqlens_k_list=pf_seqlens_k_list)

def reset_context():
    global _THECONTEXT
    _THECONTEXT = Context()