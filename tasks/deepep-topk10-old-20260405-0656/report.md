# DeepEP topk=10 Benchmark Report (PR #20413)

## Summary

Comparing SGLang inference with and without the DeepEP topk10 patch (kNumMaxTopK raised from 9 to 16).
- **Before**: No DeepEP for Qwen (topk=10 > kNumMaxTopK=9), uses `moe-a2a-backend: none`
- **After**: DeepEP enabled for Qwen with patched kNumMaxTopK=16

GB200 GPUs, 4 GPUs per node.

## Qwen3.5-397B-A17B-FP8 Results

### Aggregated Mode (1 node, TP4/DP4/EP4)

| Metric | Before (no deepep) | After (deepep low_latency) | Delta |
|--------|-------|-------|-------|
| Throughput (tok/s) | **6,914** (job 2179796) | **6,109** (job 2178929) | -11.6% |
| GPQA Accuracy (maj@8) | **86.9%** (job 2179797) | pending | -- |

Notes:
- Agg acc after (deepep) is extremely slow (~21 min/request) and may have correctness issues with dispatch tokens. Multiple attempts failed with `DeepEP dispatch assertion: x.size(0) <= num_max_dispatch_tokens_per_rank`.
- The "before" config (no deepep) is actually faster in aggregated mode.

### Prefill-Decode Mode (2 nodes: 1P + 1D, TP4/DP4/EP4)

| Metric | Before (no deepep on decode) | After (deepep low_latency on decode) | Delta |
|--------|-------|-------|-------|
| Throughput (tok/s) | **9,018** (job 2179798) | **7,850** (job 2178187) | -13.0% |
| GPQA Accuracy (maj@8) | **87.1%** (job 2179799) | **87.0%** (job 2178188) | -0.1% (within noise) |

Notes:
- Accuracy is equivalent between before/after (87.1% vs 87.0%), confirming the topk10 patch does not degrade model quality.
- PD mode shows higher throughput than aggregated mode in both before and after configs.
- The "before" config is faster because it avoids deepep overhead (using `moe-a2a-backend: none`).

## DeepSeek-V3-0324 Results

### Status: BLOCKED by Infrastructure Issues

All DSV3 jobs (2 nodes for agg, 4 nodes for PD) are failing due to ETCD lease timeout during the NVIDIA Dynamo from-source build phase. The Rust cargo build takes >10 minutes, causing the ETCD connection to expire before the SGLang server can start.

| Test | Status | Failure Mode |
|------|--------|-------------|
| DSV3 Agg perf after | FAILED | ETCD timeout + DeepEP dispatch assertion |
| DSV3 Agg acc after | RUNNING (slow) | Job 2180054 receiving requests but very slow |
| DSV3 Agg perf before | FAILED | ETCD timeout + DeepEP dispatch assertion |
| DSV3 Agg acc before | RUNNING | Job 2180055, ~28% progress |
| DSV3 PD perf after | FAILED | ETCD timeout |
| DSV3 PD acc after | FAILED | ETCD timeout |
| DSV3 PD perf before | FAILED | ETCD timeout |
| DSV3 PD acc before | FAILED | ETCD timeout |

### Root Causes

1. **ETCD Timeout**: The Dynamo from-source build (Rust cargo compilation) takes 10-15 minutes. The ETCD lease for multi-node coordination expires during this build, causing server startup failure. This affects all multi-node DSV3 jobs.

2. **DeepEP Dispatch Assertion** (`deep_ep.cpp:1233`): `x.size(0) <= num_max_dispatch_tokens_per_rank` fails when `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` is less than `chunked_prefill_size / data_parallel_size`. For DSV3 with chunked-prefill-size=16384 and DP=8, each rank can see up to 2048 tokens, but the dispatch limit was set to 1024.

3. **OOM during CUDA Graph Capture**: DSV3 agg perf configs with cuda-graph-max-bs=1024 and mem-fraction-static=0.85 run out of GPU memory. Reduced to cuda-graph-max-bs=64, mem-fraction-static=0.78.

## Key Observations

1. **DeepEP adds overhead, does not improve throughput** in these single-node (Qwen) configurations. The "before" configs without deepep are 11-13% faster.

2. **Accuracy is preserved**: Qwen PD before vs after shows 87.1% vs 87.0% (within noise), confirming the topk10 patch maintains model quality.

3. **DSV3 multi-node jobs need a pre-built Dynamo binary** to avoid the ETCD timeout issue. The from-source build is incompatible with the current ETCD lease duration.

## Job Reference

| Job ID | Test | Result |
|--------|------|--------|
| 2178929 | Qwen Agg perf after | 6,109 tok/s |
| 2179796 | Qwen Agg perf before | 6,914 tok/s |
| 2179797 | Qwen Agg acc before | 86.9% GPQA |
| 2178187 | Qwen PD perf after | 7,850 tok/s |
| 2179798 | Qwen PD perf before | 9,018 tok/s |
| 2178188 | Qwen PD acc after | 87.0% GPQA |
| 2179799 | Qwen PD acc before | 87.1% GPQA |
| 2180004 | Qwen Agg acc after | RUNNING (~17 tok/s gen, ~2 concurrent reqs, ETA: 400+ hours) |
| 2180054 | DSV3 Agg acc after | RUNNING (stalled) |
| 2180055 | DSV3 Agg acc before | RUNNING (stalled at ~28%) |

## Repeatedly Failed DSV3 Multi-Node Job IDs

Multiple submission attempts, all failing with ETCD timeout:
- DSV3 Agg perf: 2179643, 2179647, 2179769, 2179780, 2180056, 2180057, 2180169, 2180170, 2180228, 2180229, 2180326, 2180327, 2180378, 2180379, 2180434, 2180435
- DSV3 PD: 2179645, 2179646, 2179649, 2179650, 2179699, 2179701, 2179702, 2179704, 2180091, 2180092, 2180093, 2180094, 2180133, 2180134, 2180135, 2180136, 2180171, 2180172, 2180173, 2180174, 2180230, 2180231, 2180232, 2180233, 2180328, 2180329, 2180330, 2180331, 2180374, 2180375, 2180376, 2180377, 2180430, 2180431, 2180432, 2180433

Generated: 2026-04-05 05:11 PDT
