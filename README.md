# lyc_nano_vllm

从零手写的精简版 vLLM：分页 KV 缓存、前缀缓存、连续批处理与抢占、手写的 Triton flash attention（在线 softmax + GQA + causal + 分页读取）、张量并行。最初在 RTX 4060 上完成，手写过程的记录见 [PROGRESS.md](PROGRESS.md)。

**本分支 `bw1000` 是针对海光 BW1000 的优化版本。** 接口和 `main` 完全一样（`LLM`、`SamplingParams`、`generate`），改动集中在 7 个文件（+561 / −174 行）。默认负载下 decode 每步从 70.5 ms 降到 3.66 ms，prefill 从 117.6 ms 降到 43.8 ms。

> 目录名是 `lyc_nano_vllm`，import 的包名是 `lyc_nanovllm`（命名空间包）：把本仓库的上一级目录放进 `PYTHONPATH` 就能 import。

## 结果

测试条件：Qwen3-0.6B（28 层，bf16），每条 prompt 1024 个 token（另有两行是 512 和 2048）、各生成 32 个；机器空闲，每个数是 5 次的中位数。下表里 `main` 和 `bw1000` 是背靠背在同一时段测的。

| 负载 | `main`：prefill / decode 每步 | `bw1000`（HIP Graph）：prefill / decode 每步 | decode 吞吐 | prefill 快了 | decode 快了 |
|---|---|---|---|---|---|
| 4 条 × 1024 token（默认负载） | 117.6 ms / 70.48 ms | **43.8 ms / 3.66 ms** | 57 → 1094 token/s | 2.7 倍 | 19 倍 |
| 1 条 × 1024 token | 58.7 ms / 55.86 ms | 22.9 ms / 3.57 ms | 18 → 280 token/s | 2.6 倍 | 16 倍 |
| 16 条 × 1024 token | 404.4 ms / 121.11 ms | 164.1 ms / 5.85 ms | 132 → 2733 token/s | 2.5 倍 | 21 倍 |
| 4 条 × 512 token | 73.7 ms / 70.40 ms | 31.5 ms / 3.42 ms | 57 → 1168 token/s | 2.3 倍 | 21 倍 |
| 4 条 × 2048 token | 254.1 ms / 70.46 ms | 97.5 ms / 4.29 ms | 57 → 933 token/s | 2.6 倍 | 16 倍 |

默认负载下如果用逐个发射（`enforce_eager=True`），`bw1000` 是 prefill 43.9 ms、decode 每步 20.67 ms（194 token/s）。

`main` 的 decode 每步耗时和负载几乎无关：B=4 时 prompt 从 512 涨到 2048（每步要读的 KV 缓存多了 3 倍），耗时都是 70 ms 左右。GPU 要做的活变了、时间不变，说明时间不是花在 GPU 上，而是花在 CPU 逐个发射 kernel 上。`bw1000` 的 decode 耗时则随负载变化，是 GPU 受限的表现。

## 做了哪 7 项优化

每一步只改一处，改完重新计时。下表是默认负载下每做完一步时的数字（下午量的；上面的结果表是晚上把 `main` 和最终代码背靠背又量了一遍。两轮之间 `main` 的 decode 从 65.85 ms 变成了 70.48 ms，`bw1000` 的基本没变——机器是共享的，CPU 受限的 `main` 会跟着别人的负载浮动 5% 上下）：

| # | 改了什么 | 涉及文件 | prefill | decode 每步 | kernel / 步 |
|---|---|---|---|---|---|
| | `main` | | 119.4 ms | 65.85 ms | 1923 |
| 1 | 三个融合算子改成手写 Triton | `layers/layernorm.py` `layers/rotary_embedding.py` `layers/activation.py` `models/Qwen3.py` | 70.3 ms | 49.09 ms | 424 |
| 2 | decode attention 整个 batch 一次 launch，去掉每层的同步和 `torch.cat` | `layers/attention.py` | 70.0 ms | 32.45 ms | 284 |
| 3 | 初始化后退出 `torch.set_default_device` 的设备上下文 | `engine/model_runner.py` | 68.4 ms | 20.80 ms | 284 |
| 4 | prefill：去掉每层两次 `.tolist()`；causal 掩码下 attention 提前结束循环 | `engine/model_runner.py` `utils/context.py` `layers/attention.py` | 54.4 ms | 20.30 ms | 284 |
| 5 | decode 走 HIP Graph 回放 | `engine/model_runner.py` | 54.4 ms | 5.02 ms | 一步一次回放 |
| 6 | decode attention 改成 split-K（图模式下 batch < 16） | `layers/attention.py` | 54.2 ms | 3.68 ms | |
| 7 | prefill attention `num_stages=1`；各序列直接写进输出切片，去掉 `torch.cat` | `layers/attention.py` | 44.2 ms | 3.69 ms | |

（从第 5 步起 decode 走的是 HIP Graph。逐个发射模式下 `bw1000` 的 decode 每步是 21 ms 左右。）

## 每一项：量到了什么，为什么慢，怎么改

### 1. 融合算子：手写 Triton

`main` 的 decode 每步要发 1923 个 kernel，其中 83% 来自 RMSNorm、q_norm、k_norm、rotary_emb。它们是用一串普通 PyTorch 运算符写的：一个带残差的 RMSNorm 是「升 fp32 → 相加 → 求均值 → rsqrt → 乘 → 转回 bf16 → 乘 weight」，一共 11 个 kernel。用 hipprof 抓时间线，GPU 忙碌只占约 32%，其余时间在等 CPU 发下一个 kernel（空隙有近 6 万段，中位数 28 µs）。瓶颈在 CPU，不在 GPU。

给这些函数加 `@torch.compile` 能把 kernel 数降到 508 个，decode 却没变快：一次编译版的调用在 CPU 侧要 213 µs，是一次 kernel 发射的 10 倍，每步要调用 169 次。

所以换成三个手写的 Triton kernel：`_fused_add_rms_norm_kernel`（残差相加 + RMSNorm）、`_qk_norm_rope_kernel`（q_norm + k_norm + RoPE）、`_silu_and_mul_kernel`。数值流程和原来的 eager 写法逐步对齐（先转回 bf16 再乘 weight 等）。

### 2. decode attention 整个 batch 一次 launch

原来 decode 时每条序列、每一层单独 launch 一次 attention；每层开头有一次 `context.context_len.tolist()`（GPU→CPU 同步，CPU 要停下来等 GPU 把前面的 kernel 跑完）；最后用 `torch.cat` 把各序列的输出拼起来。attention 在 GPU 上每层只有几十微秒，多出来的发射在 CPU 上却要几百微秒。

新增 `_paged_decode_kernel`：grid 是（序列数，q 头数），序列长度和块表都在 kernel 里从显存读，CPU 不需要知道数值。每层的 kernel 从 14 个降到 10 个。这一步也让后面的 HIP Graph 成为可能：被捕获的前向里不再有同步。

**顺带修了一个正确性 bug。** `main` 判断要不要加因果掩码的条件是「没走分页模式，或者有前缀缓存」。一个 prefill 批里同时有前缀命中的序列和没命中的序列时，没命中那条也会走分页模式，因果掩码被关掉，它的输出是乱码。改成还要求 query 的长度大于 1。

### 3. 退出 PyTorch 的「设备上下文」

`main` 初始化时用了 `torch.set_default_device("cuda")`，最后用 `torch.set_default_device("cpu")` 还原。后者并不是「退出」，而是又挂了一个 `DeviceContext`。此后每次 torch 调用都多走一层 `__torch_function__`：每个 decode 步约 4700 次，一次 `x.view` 从 1.85 µs 变成 3.84 µs。改成 `torch.set_default_device(None)`，一行，decode 快了 36%。

### 4. prefill：去掉同步，attention 不再扫整行

- prefill 的 attention 每层要把序列长度从 GPU 取回 CPU 两次，一个 prefill 步 56 次同步。这两个值 CPU 本来就有：`prepare_prefill` 是拿着 Python 列表算的，拷上 GPU 之前顺手存进 `Context`（`utils/context.py` 加两个字段）。
- causal 掩码下第 i 个 token 只该看前 i 个，但 kernel 对每个 query 块都从第 0 列扫到最后一列，右上一大半算了再被掩掉。把循环上界收到「这个 query 块最后一行能看到的列」。

这两处让 prefill 从 68.4 ms 降到 54.4 ms（attention 少扫省 8.2 ms，同步造成的空隙少了 5.7 ms）。

### 5. decode 用 HIP Graph 回放

做完前 4 项，decode 每步还有 20 ms，而每步只有 284 个 kernel。时间花在「发射」这个动作本身：一个带十几个参数的 Triton kernel，发一次在 CPU 上要 70 µs 左右，每步 169 次；加上 113 次矩阵乘和 Python 调度。每个 decode 步的 kernel 序列和形状是固定的，所以把它们录进 HIP Graph，每步只发一次回放，CPU 不再参与。

`main` 里其实已经写了 `capture_cudagraph`，但从没跑通：当时 decode attention 每层有 `.tolist()`，而捕获期间不允许 GPU→CPU 同步。第 2 项之后这条路就能走了。另外改了四处：正式捕获前先在旁路 stream 上预热；预热时 `slot_mapping` 填 −1 而不是 0（否则会把假的 K、V 写进 KV 池的 0 号块）；张量并行大于 1 时不录图；「批超过最大档」改成读档位表。

图按 batch 档位（1、2、4、8、16、32、…、128）各录一张。batch 不是档位时用大一档的图，多出来的行是补位：`context_len = 0`、`slot_mapping = −1`。

### 6. decode attention：split-K

CPU 不再是瓶颈之后，一步 5 ms 里有一半是 decode attention 这一个 kernel（每层 83 µs）。用 `hipprof --pmc` 采硬件计数器：

| | 线程块数 | 读的字节数 | 达到的带宽 | 计算单元忙碌 |
|---|---|---|---|---|
| 原来的 kernel | 64 | 16.4 MB | 191 GB/s | 13.6% |
| split-K 版 | 512 | 16.4 MB | 503 GB/s | 33.1% |

64 个线程块少于 80 个计算单元；带宽只有上限的 15%；计算单元和访存单元都很闲。不是算力不够，也不是带宽到顶，是每个线程块串行地「读一块 K → 算 → 读一块 V → 算」，一直在等显存返回，并行的块又少。这叫延迟受限。

对症的改法：把每条序列的 K、V 沿上下文切成几片，每片一个线程块（`_decode_split_fp32_stage1`），再由第二个 kernel 按固定顺序合并（`_decode_split_fp32_stage2`）；读数据时手动预取下一块。每层的耗时从 83 µs 降到 35 µs。片数只看 batch，不看上下文长度（上下文长度只在显存里，录图时不知道）。逐个发射模式下不用它：那边瓶颈在 CPU，多一个 kernel 反而慢。

### 7. prefill attention：关掉软件流水

prefill 里 attention 占了将近一半的时间。扫描各种配置后发现块大小不用改，要改的是 Triton 的软件流水级数（`num_stages`，默认 2）：

| 单个序列的长度 | `num_stages=2` | `num_stages=1` |
|---|---|---|
| 512 | 102.5 µs | 58.6 µs |
| 1024 | 263.3 µs | 141.0 µs |
| 4096 | 2295 µs | 1285 µs |

2 级流水的本意是提前把下一块读进共享内存来掩盖访存延迟，代价是共享内存里要多存一块（57 KB，而一个计算单元只有 64 KB），寄存器也顶到上限还有溢出。在这张卡上代价大于收益。另外各序列的输出直接写进预先分配好的切片，省掉每层一次的 `torch.cat`。

## 怎么确认优化是对的

- **标准答案可信**：标准答案由 `main` 的代码用严格贪心生成，和 HuggingFace `transformers` 的实现比对，5 条 prompt × 32 个 token 全部相同。
- **kernel 级**：新写的每个 kernel 都对独立手写的 eager 公式。decode 形状下 RMSNorm、q_norm+RoPE 的结果逐位相同；decode attention 两种路径各 10 组用例，最大相对误差 0.0036。
- **端到端**：4 条 prompt 一批（batch 正好是图的一个档位）时，128 步的 token 和 `main` 全部相同。5 条一批时 160 步里有 146 步相同，不同的 14 步在同一处：那一步 `main` 的第一名只领先第二名 0.125 分，本分支里两个 token 的分值相等。两个版本每一步的 logits 本来就平均差 0.08，所以这是被舍入放大的平局，不是算错。
- **图回放**：对 12 个档位，把同样的补位输入分别用图回放和逐个发射算一遍，logits 逐位相同。
- **多轮对话**：连续三轮（让它记住 47，下一轮问是几，再问乘以 2），图模式下每一轮的 token 都和 HuggingFace 相同。

## 怎么用

```python
from transformers import AutoTokenizer
from lyc_nanovllm.user import LLM, SamplingParams

model_path = "Qwen3/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(model_path)
llm = LLM(model_path, tensor_parallel_size=1)            # enforce_eager 默认 False：decode 走 HIP Graph

prompt = tok.apply_chat_template([{"role": "user", "content": "用一句话介绍北京。"}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = llm.generate([prompt], SamplingParams(temperature=0.6, max_tokens=256), use_tqdm=False)[0]
print(llm.tokenizer.decode(out["token_ids"], skip_special_tokens=True))
```

- `enforce_eager=True` 是逐个发射，decode 每步约 21 ms。
- 张量并行大于 1 时自动退回逐个发射（图模式没有在多卡上验证过）。
- batch 不是档位（1、2、4、8、16、32、…、128）时会补位到大一档。

实测环境：海光 BW1000（gfx936，80 个计算单元，64 GB 显存），DTK 26.04，PyTorch 2.9.0（HIP 版），Triton 3.3.0（海光适配版）。

## 已知限制

- 只在 BW1000 + DTK 26.04 上测过，没有在 NVIDIA / CUDA 上跑过。用到的机制（HIP/CUDA Graph、Triton）是通用的，但 `num_stages`、split-K 的片数这些参数是按这张卡调的。
- 需要补位的 batch（例如 5 条补到 8）里，矩阵乘的行数跟着变，少数 token 可能因为末位舍入而不同。
- 分块 prefill（一批超过 16384 token）、显存不够时的抢占、张量并行大于 1：没有改动，也没有测。
- 模型最长上下文 4096 个 token（`max_model_len`）。

## 还能继续做的

现在 decode 是 GPU 受限，每步的 kernel 时间约 3.4 ms，而读完所有权重和 KV 缓存的理论下限约 1.2 ms：

- **矩阵乘**：batch 很小时矩阵乘是在读权重，现在平均 750 GB/s，`lm_head` 已经到 1116 GB/s。
- **小 kernel 的个数**：每层有 5 个只处理几行数据的 kernel，每个在这张卡上都要占约 5 µs，每步合计 0.7 ms。
- **采样器**：softmax、argmax 等一共 0.19 ms，可以写成一个 kernel。

prefill（4 条 × 1024 token）GPU 忙碌占 89%：attention 占 39%，矩阵乘只达到峰值的 70%，RoPE 那个融合 kernel 偏慢。batch 为 1 时 prefill 又变成 CPU 发射受限。
