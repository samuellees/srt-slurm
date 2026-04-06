# Qwen3.5-397B-A17B-FP8 Performance Summary on OCI GB200 NVL72

**Model:** Qwen/Qwen3.5-397B-A17B-FP8
**Platform:** OCI GB200 NVL72, 4 GPUs per node
**Container:** sglang-v0.5.9-cu129-arm64.sqsh
**Benchmark:** sa-bench, ISL=1024, OSL=1024
**Date range:** 2026-04-04 to 2026-04-06

---

## 1. Dynamo PD Disaggregated Performance

Prefill/Decode disaggregation using Dynamo frontend with SGLang backend.
All tests use DeepEP (a2a) communication and 1 prefill node + 1 decode node (4 GPUs each).

### 1a. DEP4-DEP4 + DeepGemm + DeepEP (Concurrency Sweep)

**Configuration:**
- Prefill: DP4+TP4+EP4, Decode: DP4+TP4+EP4
- MOE runner backend: deep_gemm (dg) on decode
- DeepEP all-to-all communication
- Dynamo hash: `9ad38639ef380e7f147cfaac77a71c013224fb98`

| Job ID | CC | Output Tput (tok/s) | Total Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Median TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Median TPOT (ms) | P99 TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | Mean E2EL (ms) | Status |
|--------|-----|--------------------:|-------------------:|-----------------:|---------------:|------------------:|--------------:|---------------:|------------------:|--------------:|--------------:|-------------:|---------------:|--------|
| 2180821 | 4 | 212.0 | 424.0 | 0.21 | 1403.1 | 1371.3 | 1502.4 | 17.50 | 17.52 | 17.53 | 17.50 | 18.0 | 19301.2 | PASS |
| 2180822 | 8 | 397.0 | 793.9 | 0.39 | 1476.9 | 1584.7 | 1622.5 | 18.58 | 18.58 | 18.59 | 18.58 | 19.2 | 20489.1 | PASS |
| 2180823 | 16 | 758.2 | 1516.3 | 0.74 | 1816.0 | 1811.9 | 1904.8 | 19.29 | 19.30 | 19.33 | 19.29 | 20.4 | 21546.4 | PASS |
| 2180819 | 32 | 1292.5 | 2584.9 | 1.26 | 2045.6 | 2065.7 | 2117.4 | 22.68 | 22.69 | 22.72 | 22.68 | 25.0 | 25250.1 | PASS |
| 2180824 | 64 | 2311.2 | 4622.5 | 2.26 | 2439.3 | 2453.3 | 2813.2 | 24.73 | 24.76 | 24.83 | 24.73 | 27.8 | 27734.2 | PASS |
| 2180825 | 128 | 3938.5 | 7876.9 | 3.85 | 3568.9 | 3780.6 | 5105.5 | 27.11 | 27.11 | 27.20 | 27.11 | 34.2 | 31305.1 | PASS |
| 2180826 | 256 | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | FAIL (no results) |
| 2180827 | 512 | 8814.7 | 17629.5 | 8.61 | 9849.5 | 9366.3 | 18184.5 | 42.98 | 43.45 | 45.06 | 42.98 | 294.3 | 53820.3 | PASS |
| 2180828 | 1024 | 8277.7 | 16555.4 | 8.08 | 22612.6 | 19189.6 | 53601.8 | 82.06 | 84.56 | 92.69 | 82.06 | 380.0 | 106555.3 | PASS |

**Note:** Job 2171007 (cc=32, earlier run on 2026-04-04) did not produce benchmark output files -- skipped.

**Key observations:**
- Peak output throughput at cc=512: ~8815 tok/s
- cc=1024 shows throughput degradation (8278 tok/s) with significantly higher latency
- TPOT stays stable (17-27ms) up to cc=128, then jumps at cc=512+ due to queuing
- P99 ITL spikes at cc=512 (294ms) and cc=1024 (380ms)

### 1b. TP4-DEP4 + FlashInfer-TRTLLM + DeepEP

**Configuration:**
- Prefill: TP4 (no DP/EP), Decode: DP4+TP4+EP4
- FlashInfer-TRTLLM backend for prefill
- DeepEP all-to-all communication

| Job ID | CC | Output Tput (tok/s) | Total Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Median TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Median TPOT (ms) | P99 TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | Mean E2EL (ms) | Status |
|--------|-----|--------------------:|-------------------:|-----------------:|---------------:|------------------:|--------------:|---------------:|------------------:|--------------:|--------------:|-------------:|---------------:|--------|
| 2180820 | 32 | 1350.5 | 2701.0 | 1.32 | 1317.5 | 1324.5 | 1398.9 | 22.29 | 22.28 | 22.33 | 22.29 | 24.0 | 24117.1 | PASS |

**Comparison with DEP4-DEP4 at cc=32:**
- TP4 prefill has notably lower TTFT (1318ms vs 2046ms, -36%) due to no EP overhead on prefill
- Decode TPOT is nearly identical (~22ms), as expected since decode topology is the same
- Overall E2EL is ~4.5% lower (24117ms vs 25250ms)

---

## 2. Non-Dynamo PD Disaggregated Performance (1P1D)

Same topology as Dynamo PD (1 prefill + 1 decode node, DEP4) but using the 1P1D orchestration mode.
All tests targeted cc=256.

| Job ID | CC (actual) | Output Tput (tok/s) | Total Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Median TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Median TPOT (ms) | P99 TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | Mean E2EL (ms) | Status |
|--------|------------|--------------------:|-------------------:|-----------------:|---------------:|------------------:|--------------:|---------------:|------------------:|--------------:|--------------:|-------------:|---------------:|--------|
| 2171231 | 128 | 4137.5 | 8275.0 | 4.04 | 2637.0 | 2784.0 | 4064.1 | 26.88 | 26.98 | 27.04 | 26.88 | 34.6 | 30133.8 | PASS |
| 2171877 | 256 | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | FAIL (0 successful) |
| 2177557 | 256 | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | FAIL (cancelled, time limit) |
| 2177559 | 256 | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | FAIL (no benchmark) |
| 2186186 | 256 | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | FAIL (0 successful) |
| 2186187 | 256 | 6877.1 | 13754.2 | 6.72 | 4122.3 | 4291.0 | 6733.1 | 30.65 | 30.79 | 30.92 | 30.65 | 44.0 | 35473.5 | PASS |

**Notes:**
- Job 2171231 ran with effective cc=128 (despite config name cc256), likely due to early termination or config override.
- Most cc=256 runs failed. Only job 2186187 succeeded at cc=256.
- At cc=256, output throughput reaches 6877 tok/s with mean TPOT=30.65ms.

**Comparison with Dynamo PD (same topology):**
- 1P1D at cc=128 (job 2171231): 4138 tok/s vs Dynamo cc=128 (job 2180825): 3939 tok/s -- roughly comparable (+5%)
- 1P1D at cc=256 (job 2186187): 6877 tok/s -- Dynamo cc=256 failed, but interpolating Dynamo cc=128/512 suggests similar range

---

## 3. DeepEP topk10 Aggregated Mode Performance

Tests evaluating DeepEP kNumMaxTopK increase (PR #20413) using aggregated worker mode (1 node, 4 GPUs).
Qwen3.5 uses topk=10, which requires kNumMaxTopK ≥ 11 (default=9 only supports topk≤8).
"before" = default kNumMaxTopK=9 (无 DeepEP patch, 但 Qwen3.5 topk=10 不走 DeepEP low_latency 路径),
"after" = kNumMaxTopK=11 或 16 (DeepEP patch 后支持 topk=10).

**注意**: 这里的 "before" 配置因为 topk=10 > kNumMaxTopK=9，实际不使用 DeepEP low_latency dispatch，
而是 fallback 到非 DeepEP 路径。"after" 版本才真正启用 DeepEP。因此 throughput 差异反映的是
DeepEP low_latency vs non-DeepEP 的开销差异，而非 patch 引入的回归。

**Configuration:**
- 1 aggregated node (4 GPUs), TP=4/DP=4/EP=4
- Dynamo frontend + SGLang backend
- attention: trtllm_mla, moe-runner: deep_gemm, moe-a2a: deepep, deepep-mode: low_latency
- Concurrency: 256, ISL=1024, OSL=1024, 2560 prompts

| Job ID | Variant | Setup Script | Output Tput (tok/s) | Total Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Median TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | P99 TPOT (ms) | Mean ITL (ms) | Median ITL (ms) | P99 ITL (ms) | Mean E2EL (ms) | Status |
|--------|---------|-------------|--------------------:|-------------------:|-----------------:|---------------:|------------------:|--------------:|---------------:|--------------:|--------------:|----------------:|-------------:|---------------:|--------|
| 2179796 | before (no DeepEP) | reinstall-sglang-from-source.sh | 6645.6 | 13291.1 | 6.49 | 6160.5 | 6128.1 | 11095.1 | 31.92 | 37.40 | 1555.0 | 1331.2 | 10010.8 | 38816.1 | PASS |
| 2178929 | after (topk=16) | setup-deepep-and-sglang.sh | 5865.1 | 11730.3 | 5.73 | 5689.0 | 5705.2 | 10230.0 | 37.50 | 42.52 | 1826.8 | 1631.4 | 9696.4 | 44052.0 | PASS |
| 2181459 | after-11 (topk=11) | setup-deepep-topk11-and-sglang.sh | 5771.8 | 11543.5 | 5.64 | 6239.0 | 6261.5 | 11211.8 | 37.67 | 43.15 | 1835.1 | 1615.1 | 10600.7 | 44776.5 | PASS |
| 2181460 | after-16 (topk=16) | setup-deepep-topk16-and-sglang.sh | 5741.3 | 11482.5 | 5.61 | 6372.9 | 6496.0 | 11508.7 | 37.77 | 43.36 | 1840.1 | 1611.7 | 10844.1 | 45015.8 | PASS |

**Note:** Very high ITL values across all variants are expected in aggregated mode (no PD disaggregation).

**Key observations:**
- "Before" (non-DeepEP fallback) is ~12-15% faster in output throughput than DeepEP low_latency variants
- 这不是 patch 引入的回归，而是 DeepEP low_latency dispatch 本身的额外开销（EP all-to-all 通信）
- TPOT 增加 ~18% with DeepEP (31.9ms -> 37.5-37.8ms)，反映 DeepEP dispatch overhead
- topk=11 和 topk=16 性能几乎一致（差异 <1%），说明 kNumMaxTopK 值本身对性能影响极小
- **另见**: DSV3 (topk=8) 回归测试在 `tasks/deepep-topk10/pr-data-report.md`，kNumMaxTopK=11 vs baseline 无回归 (+0.8%)

**Skipped (failed/cancelled):**
- 2178191, 2178282, 2178671, 2178824: `_fail` suffix
- 2178485: `_cancel` suffix
- 2179640, 2179802: no benchmark results (no rollup or output)
- 2181004, 2181005, 2181102, 2181103, 2181163, 2181164, 2181260, 2181261: failed (ValueError or no results)

---

## 4. Decode Loop Optimization (DLO) Tests

Tests comparing baseline vs busy-poll optimization for the decode loop.
All use Dynamo PD disaggregation (1 prefill + 1 decode node, DEP4+DeepEP).

**Key difference:** `SGLANG_DECODE_BUSY_POLL=1` (busypoll) vs `SGLANG_DECODE_BUSY_POLL=0` (baseline)

| Job ID | Mode | CC | Output Tput (tok/s) | Total Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Median TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | Median TPOT (ms) | P99 TPOT (ms) | Mean ITL (ms) | P99 ITL (ms) | Mean E2EL (ms) | Status |
|--------|------|-----|--------------------:|-------------------:|-----------------:|---------------:|------------------:|--------------:|---------------:|------------------:|--------------:|--------------:|-------------:|---------------:|--------|
| 2187540 | baseline | 8 | 557.0 | 1114.0 | 0.54 | 1706.2 | 1700.7 | 1811.9 | 12.68 | 12.68 | 12.75 | 12.68 | 13.3 | 14674.9 | PASS |
| 2187432 | busypoll | 8 | 561.6 | 1123.1 | 0.55 | 1558.0 | 1502.7 | 1682.9 | 12.70 | 12.76 | 12.76 | 12.70 | 13.2 | 14553.0 | PASS |
| 2187587 | busypoll | 32 | 1669.8 | 3339.6 | 1.63 | 1961.7 | 1971.3 | 2048.9 | 17.17 | 17.17 | 17.22 | 17.17 | 19.2 | 19529.9 | PASS |

**Skipped (failed/incomplete):**
- 2187406 (baseline-cc8): no benchmark output (earlier failed run)
- 2187408 (busypoll-cc8): no benchmark output (earlier failed run)
- 2187586 (busypoll-cc16): no logs at all

**Key observations (cc=8 comparison):**
- Busy-poll vs baseline at cc=8: throughput is nearly identical (562 vs 557 tok/s, +0.8%)
- TTFT improvement with busy-poll: 1558ms vs 1706ms (-8.7%)
- TPOT is essentially identical (12.70ms vs 12.68ms)
- Overall E2EL slightly better with busy-poll: 14553ms vs 14675ms (-0.8%)
- The busy-poll optimization shows marginal gains at low concurrency; cc=32 busypoll data available but no baseline comparison at that concurrency

---

## Summary Table (Best Results per Configuration)

| Configuration | Best CC | Output Tput (tok/s) | Req Tput (req/s) | Mean TTFT (ms) | Mean TPOT (ms) |
|---------------|---------|--------------------:|-----------------:|---------------:|---------------:|
| Dynamo DEP4-DEP4 (PD disagg) | 512 | 8,815 | 8.61 | 9,850 | 42.98 |
| Dynamo TP4-DEP4 (PD disagg) | 32 | 1,351 | 1.32 | 1,318 | 22.29 |
| 1P1D DEP4 (PD disagg) | 256 | 6,877 | 6.72 | 4,122 | 30.65 |
| Aggregated (non-DeepEP fallback) | 256 | 6,646 | 6.49 | 6,161 | 31.92 |
| Aggregated (DeepEP kNumMaxTopK=11) | 256 | 5,772 | 5.64 | 6,239 | 37.67 |
| Aggregated (DeepEP kNumMaxTopK=16) | 256 | 5,741 | 5.61 | 6,373 | 37.77 |
| DLO Baseline | 8 | 557 | 0.54 | 1,706 | 12.68 |
| DLO Busypoll | 8 | 562 | 0.55 | 1,558 | 12.70 |
| DLO Busypoll | 32 | 1,670 | 1.63 | 1,962 | 17.17 |

**Note:** "Best CC" indicates the concurrency at which the highest output throughput was achieved for that configuration. DLO tests only have limited CC data points.
