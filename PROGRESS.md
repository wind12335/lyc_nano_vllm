# lyc-nano-vllm 手搓进度打卡

> 主线文档：仓库根《手搓路线-S0到S6.md》。规则：手搓代码只写在本目录；`nanovllm/` 参考只读不改；每段完成打 tag。
> 环境：`source /home/wind12335/.venv/bin/activate`（torch 2.11+cu129）；权重在仓库根 `models/`（Qwen3-0.6B：hidden 1024 / 28 层 / 16 q 头 / 8 kv 头 / head_dim **128（config 显式）** / FFN 3072 / vocab 151936 / tie / rope_theta 1e6 / eps 1e-6 / attention_bias=False→有 q_norm·k_norm）。
> 依赖替代：flash-attn→SDPA、triton→index op，E 阶段再换真 kernel 对拍。GPU: RTX 4060 8GB。

## 契约（起笔 30 分钟，定死接口再开工）

- [x] context.py —— 8 字段（is_prefill / cu_seqlens_q / cu_seqlens_k / max_seqlen_q / max_seqlen_k / slot_mapping / context_lens / block_tables）+ set/get/reset
- [x] 槽号公式写进注释并记住：`slot = block_id × 256 + 块内偏移`（池摊平 [N×256, 1024] 的全局行号）

## A 纯CPU线：账本与决策（不碰 GPU，状态机可完整单测）

- [x] sequence.py —— 状态机 + block_table + property 族（块数向上取整 / 尾块 token 数）。单测 test_sequence.py 16/16 绿（含 pickle 往返）
- [x] block_manager.py —— free 池 / allocate（链式哈希，尾块不缓存）/ can_append / may_append 三分支（%256==1 开新块、==0 归档、否则不动）/ deallocate（还块**不清指纹**）。单测 test_block_manager.py 23/23 绿（含合租 ref_count、重新挂上、链式哈希、512 全命中、空闲不足）
- [x] scheduler.py —— 双队列 / prefill 优先早退（队头阻塞保 FCFS）/ 抢占踢队尾（deallocate+插回 waiting 队头）/ extendleft+reversed 复位。单测 test_scheduler.py 11/11 绿（假 runner 三剧本：全生命周期 / 抢占→重prefill+指纹复活 / 超长 prompt assert 暗坑复现）
- [x] tag a —— A 线（纯 CPU 决策世界）全线贯通：context + sequence(16) + block_manager(23) + scheduler(11)，全程零 GPU 依赖

## B 模型线：纯 GPU 计算（对拍 HF）——✅ 2026-11-20 完成

- [x] layers：RMSNorm / SiluAndMul / RoPE / 线性层全家（含完整 TP 机器）—— test_layers.py 全绿
- [x] qwen3.py —— 五类拼装（含挑末行 compute_logits）
- [x] loader.py —— cat 式 + weight_loader 挂载式混合（跟参考对齐）
- [x] attention —— ★超越计划：没写 SDPA 笨版，直接手搓 triton flash attention（在线 softmax + GQA + causal + 分页 KV 读）单测双绿
- [x] 验收：test_model_diag.py prefill 末位 logits 与 HF top5 全对（首 token"首都"一致；atol=1e-2 偏严，bf16 噪声 ~0.06 属正常）
- [x] tag b

## C 焊接线：分页会师 ——✅ 2026-11-20 完成

- [x] KV 池 [2,28,块数,256,8,128] + triton 散射写 store_kvcache_kernel（grid=每 token 一 program，含 stride 合同 assert）
- [x] paged 读：自研 FA kernel 的 IS_PAGED 分支（查块表寻址 + 尾块截断）—— test_kernel_diag A2 单测绿
- [x] varlen 拼龙：host 侧按 cu_seqlens 切段逐段调 kernel（causal_offs 支持缓存偏移三角）
- [x] model_runner.py —— prepare_prefill/prepare_decode/warmup/allocate_kv_cache/capture_cudagraph 全写完
- [x] 验收：user_talk.py 端到端吐出通顺中文（含 <think> 推理块）＝事实上的整线验收
- [x] tag c

## D 外壳：engine ——✅ 2026-11-20 完成

- [x] llm_engine.py 三拍 + generate + atexit；llm.py 门面；user_talk.py 交互入口（已套 chat 模板）
- [x] 验收：单请求全流程通过（batch=2 交错 / 抢占触发 / bench 吞吐对比留作 E 线顺手项）
- [x] tag d

## E 换器官（每换一个对拍 golden）—— 未开工

- [x] ~~散射写换 triton kernel~~ —— 建成即 triton（C 线直接用了）
- [ ] CUDA Graph 路径实测：代码已写（capture_cudagraph + 档位回放），但至今只跑过 enforce_eager=True；去掉它首次点火上电对拍
- [ ] bench 对比原版吞吐（prefill 55tok/s / decode 23tok/s 当前基线）
- [ ] greedy 32 token 与 HF 逐 id 相等 → 存 golden.json（正式版基准，供后续所有改动对拍）
- [ ] （目标已锁定）TP=2：linear 切分 + all_reduce + shm 指令广播 + Sequence pickle 增量传输；单卡双进程可模拟
