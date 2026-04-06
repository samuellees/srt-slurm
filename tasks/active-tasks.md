# 活跃任务跟踪

**最后更新**: 2026-04-05 05:35 PDT

---

## 1. KV Transfer Speed Fix — 性能验证

**目录**: `tasks/kv-transfer-speed/`
**状态**: ✅ 深度 profiling 已完成 | ✅ 4.5ms vs 30ms gap 根因已定位

### 批量优化实验结论

通过严谨的 A/B 对比实验（添加 `[KV-BATCH-FIX]` 日志标记 + 传输耗时 instrumentation），得出明确结论：

**原假设错误**：以为每次 `batch_transfer_sync` 有 ~30ms RDMA 开销，30 层 × 30ms = 900ms。实际上：

1. **NVLink 而非 RDMA**：`MC_FORCE_MNNVL=1` 下使用 NVLink，单次调用仅 ~0.5ms
2. **原代码已并行**：`enable_custom_mem_pool=True` 时，原代码通过 `ThreadPoolExecutor` 并发提交 30 层传输
3. **稳态传输近零开销**：初始内存注册 ~22-30ms 后，后续传输仅 0.5ms

| 测试 | Before | After | Delta |
|------|--------|-------|-------|
| cc64 throughput | 3,246 tok/s | 3,242 tok/s | -0.1% |
| cc512 throughput | 9,816 tok/s | 9,599 tok/s | -2.2% |

### 深度 Profiling 结果 (Experiment 3, cc8 parallel mode, Job 2179652)

对 `mooncake/conn.py` 的 `transfer_worker` 和 `_send_kvcache_generic` 插桩计时，35 次稳态传输的分解：

| 阶段 | 耗时 | 占比 |
|------|------|------|
| kv_send (NVLink) | 2.83ms | 62% |
| aux_send (TCP) | 1.19ms | 26% |
| extra/mamba state | 0.47ms | 10% |
| queue_wait + setup + sync | ~0.08ms | ~2% |
| **总计** | **~4.5ms** | |

**kv_send 内部分解**:
- 96.5% 在 `engine.batch_transfer_sync`（实际 NVLink 传输）
- 3.2% CPU 侧工作（index grouping, address computation）— 可忽略
- NVLink 有效带宽: 6.1 GB/s / ~225 GB/s 单向 = 仅 **2.7% 利用率**
- 原因: 每层传输仅 512KB，太小无法饱和 NVLink

**关键发现**:
- Warmup 惩罚: 前 ~8 请求每次 280-335ms（NVLink 内存页注册一次性开销）
- `aux_send` (TCP, 1.19ms, 26%) 是隐藏成本 — 因 mooncake bug 被迫走 TCP 而非 NVLink
- 后续实验（batched mode cc8, parallel cc64）因集群 preempt 未完成

详见 `tasks/kv-transfer-speed/acc-test/experiment-log.md`

### 4.5ms vs ~30ms 差距 — 根因已定位

4.5ms 是准确的 NVLink 传输时间。另外 ~25ms 来自 **Scheduler 事件循环的 polling 架构**，不在传输路径本身。

**完整 pipeline 及延迟分解**:

| 阶段 | 延迟 | 轮询位置 |
|------|------|---------|
| 1. Prefill forward 完成 → `send_kv_chunk` 入队 | ~0ms | `process_batch_result` 内立即执行 |
| 2. `transfer_worker` 出队 + NVLink 传输 | ~2.8ms | 后台线程 |
| 3. `aux_send` (TCP) | ~1.2ms | 后台线程 |
| 4. ZMQ status 通知 decode | ~0.06ms | 后台线程 |
| 5. **Decode scheduler 轮询 `pop_transferred()`** | **~11-34ms** | decode 事件循环，每次迭代仅轮询一次 |
| 6. **Decode `process_batch_result_prebuilt`** | **~11-34ms** | 下一次迭代 |
| **总计** | **~26-72ms (均值 ~38ms)** | |

**五个根因**:

1. **Prefill scheduler 循环延迟** (`prefill.py:384-413`): `send_kv_chunk` 在 `process_batch_result` 中调用，必须等 `run_batch` 返回。prefill forward 对 1024 token 需 200-500ms。`process_disagg_prefill_inflight_queue` 每循环仅轮询一次传输完成状态。

2. **Decode scheduler 循环延迟** (`decode.py:1077-1100`): `pop_transferred()` 在 `process_decode_queue()` 中调用，每 decode 迭代仅执行一次。Decode step 耗时 ~11ms (cc8) 到 ~34ms (cc512)。

3. **Bootstrap 握手开销** (`decode.py:620-765`, `prefill.py:265-347`): 传输前需完成 bootstrap 握手（创建 receiver → 解析 DP rank → 预分配 KV pool → 发送 metadata），每步仅在 scheduler 轮询时推进，需 2-3 个 decode 循环迭代。

4. **多阶段 pipeline 的 polling 间隔叠加**: 传输完成用 `KVPoll` 枚举轮询（非事件驱动回调），每阶段引入一个 scheduler 循环周期的延迟。

5. **Gloo all-reduce 同步** (`decode.py:1000-1001`): `poll_and_all_reduce_attn_cp_tp_group` 需所有 TP rank 达到同一轮询点，最慢的 rank 决定进度。

**为什么 30-40 req/s**: cc512 下 decode step ~34ms，每次轮询处理 1-2 个新完成的传输 → 1000/34 × 1.5 ≈ ~44 req/s

**优化方向**:
- [ ] **事件驱动替代 polling**: 传输完成后立即回调通知 scheduler（影响最大）
- [ ] **解耦传输轮询与 forward**: 在单独线程或 microbatch 之间轮询
- [ ] **利用 overlap 模式**: `event_loop_overlap_disagg_prefill` (prefill.py:415) 已存在，可在当前 batch forward 期间处理上一 batch 的传输结果

---

## 2. DeepEP topk=10 PR #20413 测试

**目录**: `tasks/deepep-topk10/`
**状态**: 🔄 重新开始

之前的实验记录已归档至 `tasks/deepep-topk10-old-20260405-0700/`。

### 待规划
- 测试目标：评估 DeepEP topk=10 patch (PR #20413) 前后的性能和精度变化
- 测试模型：Qwen3.5-397B-A17B-FP8 / DeepSeek-V3-0324
- 测试模式：Aggregated / PD disaggregated
- 容器构建方案：待定

---

## 3. CuteDSL FP4 MoE + One-Sided All2All 调研

**目录**: `tasks/cutedsl-fp4-research/`
**状态**: ❌ 阻塞 — CuteDSL + DeepEP 集成不完整（渐进式测试全面验证完毕）

### 渐进式测试结果

**Phase 0 (环境)**: ✅ 所有依赖正常 — `cutlass._mlir`, `flashinfer.cute_dsl`, `deep_ep` 导入均通过

**Phase 1 (功能测试)**: ❌ Decode worker 在首次推理请求时崩溃

测试过程中修复的基础设施问题：
- 从 dynamo 前端切换到 sglang 前端（消除版本不兼容）
- 从源码重新编译 DeepEP（修复 CUDA cache 过期导致的 "named symbol not found"）
- 修复 cutlass 包冲突（nvidia-cutlass 覆盖 nvidia-cutlass-dsl）
- 禁用 CUDA graph（FP4 stride 不兼容）
- DeepEP kNumMaxTopK=16（Qwen3.5 topk=10）

### 三种失败模式

1. **Shape mismatch** (Job 2180561): `AssertionError: w1 last dim * 2 must equal k, got 2048 vs k=2048`
   - DeepEP NVFP4 dispatch 输出 `[E, m, hidden_packed]`，CuteDSL 期望 `[m, k_packed, E]`
2. **Illegal memory access** (Job 2180640, BF16 dispatch workaround): CuteDSL kernel 执行后产生 corrupt output → `gemma_fused_add_rmsnorm` 崩溃
3. **Code path 限制**: CuteDSL 仅通过 `DeepEPMoE.forward_flashinfer_cutedsl` → `apply_without_routing_weights` 集成，flashinfer A2A 后端走不同路径

### 根因分析

Layout 不匹配（已有最小复现 `tasks/cutedsl-fp4-research/repro_test.py`）:

- **flashinfer 代码** (`flashinfer_cutedsl_moe.py:88`): 预量化路径解包为 `m, k_by_2, num_experts = a_q.shape`（仅适配 `[m, k//2, E]`）
- **DeepEP dispatch**: 输出为 `[num_experts, m, hidden//4]` uint32 → `[E, m, k]` uint8
- **flashinfer 文档** (line 43-44) 写的是 `[num_experts, m, k//2]`，但代码按 `[m, k//2, E]` 解包 — **文档和代码矛盾**
- **sglang** (`ep_moe/layer.py:316-322`) 直接传 DeepEP 输出，没做 layout 转换

**结论**: staging-buffer sglang 分支的 CuteDSL + DeepEP 集成不完整，数据 layout 合约未对齐

详见 `tasks/cutedsl-fp4-research/bug-analysis.md`

### Benchmark 结果 (FP8 baseline 对比)

| 配置 | Job ID | 状态 | Throughput | TTFT | TPOT |
|------|--------|------|-----------|------|------|
| fp8-dg-deepep | 2178803 | ✅ | 7,647 tok/s | 2,234ms | 30.3ms |
| fp8-trtllm-nodpep | 2178804 | ✅ | 8,784 tok/s | 2,158ms | 26.1ms |
| nvfp4-trtllm-nodpep | 2178802 | ❌ | CUBLAS crash |
| nvfp4-cutedsl-deepep | 2179526, 2180561 | ❌ | Shape mismatch |
| nvfp4-cutedsl-deepep (bf16 dispatch) | 2180640 | ❌ | Illegal memory access |

### 待办
- [ ] 报告 CuteDSL + DeepEP shape mismatch bug 给 FlashInfer/SGLang 团队
- [ ] 修复 `forward_flashinfer_cutedsl` 中 DeepEP dispatch output 的 reshape
- [ ] 或尝试 `flashinfer_cutlass` runner backend（走 `apply()` → `flashinfer_cutlass_fused_moe`，可能有可用集成路径）

---

## 4. Dynamo-ACC-NVFP4 精度测试 (nodpep)

**状态**: ✅ 完成
**Job ID**: 2177948
**结果**: **GPQA 86.6%** (8次重复: 0.859, 0.879, 0.848, 0.859, 0.894, 0.874, 0.843, 0.874)

---

## 5. Dynamo-ACC 精度测试 (dpep)

**状态**: ❌ 失败
**Job ID**: 2177928
**失败原因**: Decode `context-length: 4096` 太小，GPQA `max_tokens: 65536` 被拒

---

## 6. cc32 dg-dpep CUDA Graph 死锁 Bug

**状态**: ✅ 已修复并验证，regression sweep 运行中

### 根因分析

**错误现象**: cc32 + `deep_gemm` + `deepep` low_latency 在 decode worker CUDA graph capture 阶段 100% 死锁。

**死锁位置**: `cuda_graph_runner.py` `capture_one_batch_size()` → bs=8 CUDA graph capture 期间

**根因** — DeepGEMM warmup 内存估算遗漏 FP8 scale tensor:

1. **`reducing max_m` heuristic** (`compile_utils.py:177-190`): 比较 `get_available_gpu_memory()` 和 `get_memory_requirement()`，不够则将 max_m 减半（16384→8192→4096）
2. **`get_memory_requirement()` (line 233-239) 返回 17.0GB，但漏算了 `lhs_s` FP8 scale tensor (0.25GB)**
3. **实际需要 17.25GB**，cc32 可用 17.35GB > 估算 17.0GB → heuristic **不触发**
4. **17.35 - 17.25 = 仅 0.10GB margin** → CUDA workspace/overhead 不够 → **OOM**
5. **OOM 异常传播** → `ca_comm.capture().__exit__()` (`custom_all_reduce.py:186-189`) 的 `finally` 块
6. **`register_graph_buffers()` 调用 `dist.broadcast_object_list()`** — 集合通信需要所有 rank 参与
7. **Rank 1-3 仍在 `model.forward()` 做 DeepEP all-to-all** → 集合通信不匹配 → **永久死锁**

**日志证据**: tqdm 显示 `0%|0/16384` 后 28ms 内直接跳到 `Registering 0 cuda graph addresses`，确认异常发生在 buffer 分配阶段

**为什么 cc64/cc256 不死锁**:

| 配置 | 可用内存 | 估算需要 | 实际需要 | max_m 缩减触发? | 结果 |
|------|---------|---------|---------|----------------|------|
| cc32 | 17.35 GB | 17.0 GB | 17.25 GB | **否**（17.35>17.0） | OOM → 死锁 |
| cc64 | 15.87 GB | 17.0 GB | 17.25 GB | **是**（缩减到 8192, ~8.5GB） | ✅ 通过 |
| cc256+ | 更少 | 17.0 GB | 17.25 GB | **是** | ✅ 通过 |

**Bug 位置**: `compile_utils.py:233-239` — `get_memory_requirement()` 漏算 FP8 scale tensor

### 修复（已应用并验证）

**两部分修改**（`sglang/python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py`，sglang 和 sglang-stage-buffer 两个分支均已修改）:

**Fix A — 补全 `get_memory_requirement()` 公式**: 为 `GEMM_NT_F8F8BF16`、`GROUPED_GEMM_NT_F8F8BF16_CONTIG`、`GROUPED_GEMM_NT_F8F8BF16_MASKED` 三种 FP8 kernel 添加 `lhs_s` 和 `rhs_s` scale tensor 内存。关键的 MASKED 类型从 17.0GB → 17.25GB。

**Fix B — 1.0GB 安全 margin**: 内存预算检查和 while 循环均加入 `_SAFETY_MARGIN_GB = 1.0`，防止窄 margin OOM。

**验证结果**:
- Before: `Required: 17.0GB, Available: 17.35GB` → heuristic 不触发 → OOM → **死锁**
- After: `Required: 17.25GB, Available: 17.35GB (margin: 1.0GB)` → `reducing max_m to 8192` → **CUDA graph capture 成功** ✅

详见 `tasks/cc32-deadlock/analysis.md`

### Regression Sweep（运行中）

| Job ID | 配置 | 状态 |
|--------|------|------|
| 2180819 | dep4-dep4-dg-dpep-cc32 | ✅ CUDA graph 通过，benchmark 运行中 |
| 2180820 | tp4-dep4-dg-dpep-cc32 | ✅ CUDA graph 通过，benchmark 运行中 |
| 2180821 | dep4-dep4-dg-dpep-cc4 | 🏃 运行中 |
| 2180822 | dep4-dep4-dg-dpep-cc8 | 🏃 运行中 |
| 2180823 | dep4-dep4-dg-dpep-cc16 | 🏃 运行中 |
| 2180824 | dep4-dep4-dg-dpep-cc64 | 🏃 运行中 |
| 2180825 | dep4-dep4-dg-dpep-cc128 | 🏃 运行中 |
| 2180826 | dep4-dep4-dg-dpep-cc256 | 🏃 运行中 |
| 2180827 | dep4-dep4-dg-dpep-cc512 | 🏃 运行中 |
| 2180828 | dep4-dep4-dg-dpep-cc1024 | 🏃 运行中 |

---

## 当前运行中的 Job

| Job ID | 任务 | 状态 | 备注 |
|--------|------|------|------|
| 2180819-2180828 | cc32 fix regression sweep | 🏃 运行中 | cc4~cc1024 全量 sweep (10 jobs) |

---

## 已完成任务

### ✅ KV Transfer 队列分片修复
- `bootstrap_room % len(queues)` + ZMQ 线程安全锁
- cc512: +8.4% 吞吐, -23.5% TTFT

### ✅ Dynamo 全配置 Sweep
- `recipes/qwen3.5/dynamo/` 下所有配置已跑完
- cc32 dg-dpep 两个配置失败（见 Bug #6）

### ✅ Dynamo-nsys Profiling
- Job 2177557 已完成 (4h 超时)

### ✅ KV Transfer Speed Fix（batching 优化）
- 严谨 A/B 实验证明无收益，详见 #1
