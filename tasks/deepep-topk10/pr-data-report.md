## DeepEP `kNumMaxTopK` Increase: Performance & Accuracy Test Results

### Context

PR [#20413](https://github.com/sgl-project/sglang/pull/20413) increases DeepEP's `kNumMaxTopK` constant in `csrc/kernels/internode_ll.cu` to support MoE models with `topk > 8` (e.g., Qwen3.5-397B with `topk=10`). The default value is `9`, which only supports up to `topk=8`. We tested two candidate values: **11** (minimum for topk=10) and **16** (generous headroom).

### Test Environment

| Item | Value |
|------|-------|
| **Hardware** | NVIDIA GB200 NVL72 |
| **Container** | `sglang-v0.5.9-cu129-arm64.sqsh` |
| **SGLang** | v0.5.9 (source install from `sglang-stage-buffer`) |
| **DeepEP mode** | `low_latency` |
| **DeepEP modification** | `sed` patch on `csrc/kernels/internode_ll.cu`, rebuilt with `TORCH_CUDA_ARCH_LIST=10.0` |
| **Benchmark tool** | sa-bench (`benchmark_serving.py`) |
| **Accuracy eval** | GPQA Diamond (198 examples, repeat=8, maj@8) |

**DeepSeek-V3-0324** (topk=8): 2 nodes, 8 GPUs, TP=8 / DP=8 / EP=8, aggregated mode
**Qwen3.5-397B-A17B-FP8** (topk=10): 1 node, 4 GPUs, TP=4 / DP=4 / EP=4, aggregated mode

Both use: `attention-backend=trtllm_mla/mha`, `moe-runner-backend=deep_gemm`, `moe-a2a-backend=deepep`, `ep-dispatch-algorithm=static`, `eplb-algorithm=deepseek`, `disable-radix-cache=true`.

**Performance runs**: `max-running-requests=256`, `mem-fraction-static=0.78`, `cuda-graph-max-bs=256`
**Accuracy runs**: `max-running-requests=128`, `mem-fraction-static=0.78`, `cuda-graph-max-bs=128`

---

### Performance Results (sa-bench, ISL=1024, OSL=1024, 2560 prompts, concurrency=256, request_rate=inf)

#### DeepSeek-V3-0324 (topk=8, regression test)

| Metric | Before (kNumMaxTopK=9) | After (kNumMaxTopK=11) | After (kNumMaxTopK=16) |
|--------|----------------------:|----------------------:|----------------------:|
| **Output tok/s** | 6,534.61 | 6,589.09 | 6,452.80 |
| **Total tok/s** | **13,069.22** | **13,178.19 (+0.8%)** | **12,905.59 (-1.3%)** |
| Mean TTFT (ms) | 5,942.33 | 5,865.40 | 5,825.73 |
| Median TTFT (ms) | 5,987.60 | 5,891.94 | 5,822.05 |
| P99 TTFT (ms) | 11,204.44 | 10,965.33 | 10,864.20 |
| Mean TPOT (ms) | 33.36 | 33.11 | 33.98 |
| Median TPOT (ms) | 33.36 | 33.15 | 33.96 |
| P99 TPOT (ms) | 38.57 | 38.24 | 39.05 |
| Mean ITL (ms) | 1,625.26 | 1,613.17 | 1,655.09 |
| Median ITL (ms) | 1,418.42 | 1,407.06 | 1,456.43 |
| P99 ITL (ms) | 9,636.48 | 9,594.69 | 9,524.98 |
| Mean E2EL (ms) | 40,072.78 | 39,741.89 | 40,582.52 |
| P99 E2EL (ms) | 40,619.16 | 40,187.91 | 41,193.02 |
| Req throughput (req/s) | 6.38 | 6.43 | 6.30 |
| Duration (s) | 401.16 | 397.85 | 406.25 |
| Job ID | 2181463 | 2181158 | 2181159 |

#### Qwen3.5-397B-A17B-FP8 (topk=10, new model support)

| Metric | kNumMaxTopK=11 | kNumMaxTopK=16 |
|--------|---------------:|---------------:|
| **Output tok/s** | 6,022.33 | 5,958.78 |
| **Total tok/s** | **12,044.67** | **11,917.56 (-1.1%)** |
| Mean TTFT (ms) | 6,305.83 | 6,432.77 |
| Median TTFT (ms) | 6,294.92 | 6,460.24 |
| P99 TTFT (ms) | 11,947.20 | 12,185.73 |
| Mean TPOT (ms) | 36.34 | 36.66 |
| Median TPOT (ms) | 36.32 | 36.63 |
| P99 TPOT (ms) | 41.80 | 42.33 |
| Mean ITL (ms) | 1,770.07 | 1,786.05 |
| Median ITL (ms) | 1,572.38 | 1,581.77 |
| P99 ITL (ms) | 10,188.29 | 10,422.86 |
| Mean E2EL (ms) | 43,477.21 | 43,939.78 |
| P99 E2EL (ms) | 43,900.61 | 44,559.13 |
| Req throughput (req/s) | 5.88 | 5.82 |
| Duration (s) | 435.29 | 439.93 |
| Job ID | 2181459 | 2181460 |

---

### Accuracy Results (GPQA Diamond, 198 examples, repeat=8, maj@8)

#### Qwen3.5-397B-A17B-FP8

| Config | kNumMaxTopK | Mean Score | Individual Scores |
|--------|:-----------:|:----------:|-------------------|
| after-11 | 11 | **0.869** | 0.874, 0.884, 0.859, 0.843, 0.879, 0.864, 0.879, 0.874 |
| after-16 | 16 | **0.875** | 0.864, 0.889, 0.874, 0.848, 0.874, 0.904, 0.874, 0.874 |

Both values produce equivalent accuracy (difference is within noise across the 8 repeats, std=0.332).

#### DeepSeek-V3-0324 (topk=8, regression test)

| Config | kNumMaxTopK | Mean Score | Individual Scores | Job ID |
|--------|:-----------:|:----------:|-------------------|--------|
| before (baseline, run 1) | 9 | **0.605** | 0.571, 0.571, 0.581, 0.596, 0.616, 0.646, 0.611, 0.646 | 2186261 |
| before (baseline, run 2) | 9 | **0.592** | 0.571, 0.571, 0.626, 0.606, 0.566, 0.591, 0.606, 0.601 | 2186461 |
| after-11 | 11 | **0.595** | 0.616, 0.566, 0.591, 0.611, 0.606, 0.596, 0.576, 0.601 | 2185914 |
| after-16 | 16 | **0.595** | 0.601, 0.581, 0.591, 0.596, 0.611, 0.606, 0.611, 0.566 | 2185915 |

All four runs produce equivalent accuracy (~0.592-0.605), well within noise. Baseline itself varies by 0.013 across two runs. The patch does not degrade DSV3 accuracy.

---

### Summary

| | kNumMaxTopK=11 | kNumMaxTopK=16 |
|-|:-:|:-:|
| DSV3 throughput vs baseline | **+0.8%** | **-1.3%** |
| DSV3 TPOT vs baseline | -0.8% better | +1.9% worse |
| DSV3 GPQA accuracy | 0.595 (baseline: 0.605/0.592) | 0.595 (baseline: 0.605/0.592) |
| Qwen throughput (topk=10 works) | baseline | -1.1% vs 11 |
| Qwen GPQA accuracy | 0.869 | 0.875 |

### Recommendation

**`kNumMaxTopK = 11`** is the recommended value for this PR:

1. **No performance regression on DSV3** -- throughput is +0.8% vs the default `kNumMaxTopK=9`, within noise but confirms no penalty.
2. **Enables Qwen3.5 topk=10** -- the primary goal of this PR, verified to work correctly with 12K+ total tok/s.
3. **Accuracy is preserved on both models**:
   - DSV3: GPQA 0.595 (after-11) vs 0.605/0.592 (baseline, 2 runs), within noise.
   - Qwen3.5: GPQA 0.869 (after-11) vs 0.875 (after-16), both within noise.
4. **kNumMaxTopK=16 has a small throughput penalty** -- ~1.3% on DSV3, ~1.1% on Qwen vs 11. This suggests keeping the value as small as needed is better for performance.
5. **11 supports up to topk=10** -- sufficient for all known MoE models (DSV3 topk=8, Qwen3.5 topk=10). Future models with topk>10 would need another bump.
