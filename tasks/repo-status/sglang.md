# SGLang 代码仓库状态

**日期**: 2026-04-06
**路径**: `/home/lsam/lustre/projects/qwen3.5/sglang`

---

## 版本信息

| 项目 | 值 |
|------|------|
| **分支** | `main` |
| **最新 commit** | `3837588a4` — Temporarily disable TestReturnRoutedExperts since it's flaky (#21267) |
| **本地分支** | `main` (当前), `fix/flashinfer-trtllm-renormalize-routing`, `pr-20413` |

---

## 未提交改动 (6 files, +192/-18)

### 1. `python/sglang/srt/disaggregation/decode.py` (+81)

**Decode 循环优化 & 诊断日志**

- **Post-forward 二次 polling**: 在 `event_loop_normal_disagg_decode` 和 `event_loop_overlap_disagg_decode` 中，`run_batch()` 之后增加了 `self.process_decode_queue()` 调用。在 GPU forward 期间完成的 KV transfer 可以提前一个 iteration 被发现，减少 polling gap。
- **Transfer 完成时间日志**: `DecodeTransferQueue` 中 `KVPoll.Success` 时记录 `transfer_queue_to_success_ms`，由 `SGLANG_LOG_POLLING_GAP=1` 环境变量控制。
- **迭代计时日志**: 每 50 次迭代输出 `iter_ms`, `bs`, `waiting_q`, `transfer_q`, `prealloc_q`，用于分析 decode 循环瓶颈。

**状态**: 实验性优化，已验证 cc8 场景 TTFT 减少约 9ms (1.1%)。

### 2. `python/sglang/srt/entrypoints/engine.py` (+30)

**RPC 端口预留 (port stealing 修复)**

- 在 `Engine._create()` 中，如果 `rpc_ipc_name` 是 TCP 模式（`enable_dp_attention` 时），在 subprocess 加载模型期间用 placeholder socket 占住端口。
- 解决了多 worker 共享节点时 ZMQ bind 端口被其他进程抢占的问题 (`Address already in use`)。
- placeholder socket 在 ZMQ bind 之前释放。

**状态**: Bug fix，已验证有效。

### 3. `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py` (+38/-13)

**DeepGemm warmup 内存估算修复**

- `_BaseWarmupExecutor.get_memory_requirement()` 现在包含 FP8 scale tensors (lhs_s, rhs_s) 的 float32 内存占用，之前被遗漏导致 OOM。
- 添加了 1GB 安全余量 (`_SAFETY_MARGIN_GB`)，避免内存刚好够但因碎片化失败。
- 影响 `GEMM_NT_F8F8BF16`, `GROUPED_GEMM_NT_F8F8BF16_CONTIG`, `GROUPED_GEMM_NT_F8F8BF16_MASKED` 三种 kernel type。

**状态**: Bug fix，可提交为独立 PR。

### 4. `python/sglang/srt/managers/scheduler_profiler_mixin.py` (+56)

**环境变量自动 profiling**

- 新增 `_auto_configure_profiling_from_env()` 方法，从环境变量 (`PROFILE_TYPE`, `PROFILING_MODE`, `PROFILE_{MODE}_START_STEP/STOP_STEP`) 自动启动 profiling。
- 仅在 `disable_cuda_graph=True` 时生效（prefill worker），decode worker 需通过 HTTP `/start_profile` 触发（cuda graph capture 会干扰 step 计数）。
- 用于 Dynamo 部署模式下没有 HTTP endpoint 可用的场景。

**状态**: srt-slurm nsys profiling 配套功能。

### 5. `benchmark/gsm8k/bench_sglang.py` (+68/-2)

GSM8K benchmark 脚本增强。

### 6. `python/sglang/test/simple_eval_gsm8k.py` (+5)

GSM8K eval test 小调整。

---

## 本地分支

### `fix/flashinfer-trtllm-renormalize-routing` (1 commit ahead of main)

**flashinfer 0.6.6 routingRenormalize kernel bug 绕过**

- 修改 `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py` (+48/-1)
- 对 `RoutingMethodType.RenormalizeNaive` 路径，用 Python 计算 topk + 调用 routed GEMM-only 路径，绕过 flashinfer C++ kernel 的错误结果。
- Qwen3.5 (256 experts, topk=8, RenormalizeNaive) 受此 bug 影响。

**状态**: Workaround，待 flashinfer 修复后移除。已验证精度恢复正常。

### `pr-20413`

DeepEP `kNumMaxTopK` 增加的相关分支（无额外 commit，可能已合并到 main 的测试配置分支）。

---

## 另一份代码: sglang-stage-buffer

**路径**: `/home/lsam/lustre/projects/qwen3.5/sglang-stage-buffer`

| 项目 | 值 |
|------|------|
| **分支** | `staging_buffer` |
| **最新 commit** | `a32b4fba9` — Merge origin/staging_buffer into staging_buffer |
| **上游合并到** | sglang main 的 `ca2b2130b` ([PD] Tiny cleanup after KVReceiver refactor #21760) |

### 未提交改动 (6 files, +180/-13)

与 sglang main 的改动大部分相同（decode.py polling 优化、engine.py 端口预留、compile_utils.py 内存修复、scheduler_profiler_mixin.py 自动 profiling），另外还有:

- `python/sglang/srt/layers/moe/flashinfer_cutedsl_moe.py` (+2/-2): 为 `a_q` 和 `a_q_sf` 添加 `.contiguous()` 调用，修复非连续 tensor 的 `.view()` 报错。
- `python/sglang/srt/utils/__init__.py` (+1): 从 `network` 模块导出 `get_local_ip_auto`, `get_zmq_socket`。
