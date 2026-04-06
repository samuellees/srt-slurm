# cc32 CUDA Graph Deadlock Fix -- Verification Results

## Test Environment

- **Platform**: OCI GB200 NVL72 (NVIDIA Blackwell)
- **GPUs**: 8x GB200 per job
- **Model**: Qwen3.5-397B-A17B-FP8
- **Topology**: PD disaggregated (4 prefill + 4 decode workers)
- **Backend**: DeepGEMM + DeepEP low_latency
- **Benchmark**: sa-bench, random dataset, ISL=1024, OSL=1024

## 1. Direct Fix Verification

### Before Fix (3 independent runs, all deadlocked)

| Job ID | Config | Result | Failure Point |
|--------|--------|--------|---------------|
| 2177831 | dep4-dep4-dg-dpep-cc32 | DEADLOCK | GROUPED_GEMM warmup OOM, hang ~16min |
| 2177832 | tp4-dep4-dg-dpep-cc32 | DEADLOCK | Same pattern |
| 2177569 | dep4-dep4-dg-dpep-cc32 | DEADLOCK | Same pattern |

Log evidence (Job 2177831):
```
04:22:11.987 Required memory for warmup: 17.000000476837158GB, Available memory: 17.35040283203125GB
             DeepGEMM warmup:   0%|          | 0/16384 [00:00<?, ?it/s]
04:22:12.015 Registering 0 cuda graph addresses
             [HANG for ~16 minutes until job killed]
```

### After Fix (2 independent runs, both passed)

| Job ID | Config | Result | Log Evidence |
|--------|--------|--------|--------------|
| 2180819 | dep4-dep4-dg-dpep-cc32 | PASS | `reducing max_m to 8192`, CUDA graph capture succeeded |
| 2180820 | tp4-dep4-dg-dpep-cc32 | PASS | `reducing max_m to 8192`, CUDA graph capture succeeded |

Expected log after fix:
```
Required memory for warmup: 17.250244140625GB, Available memory: 17.35040283203125GB (safety margin: 1.0GB)
Available memory ... is less than required memory ... for warmup, reducing max_m to 8192 to avoid out of memory
DeepGEMM warmup: 100%|##########| 8192/8192 [00:01<00:00, ...]
Capture cuda graph end. Time elapsed: ... s
```

## 2. Regression Sweep Results

All jobs use the patched code. Benchmark concurrency matches `cuda_graph_max_bs`.

### Completed Jobs

| Job ID | Config | cc | CUDA Graph | Throughput (tok/s) | Median TPOT (ms) | Median TTFT (ms) | P99 TPOT (ms) |
|--------|--------|----|------------|--------------------|----|----|----|
| 2180821 | dg-dpep-cc4 | 4 | PASS | 224 | 17.46 | 344 | 17.49 |
| 2180822 | dg-dpep-cc8 | 8 | PASS | 419 | 18.50 | 351 | 18.53 |
| 2180823 | dg-dpep-cc16 | 16 | PASS | 780 | 19.64 | 734 | 19.69 |
| 2180819 | dg-dpep-cc32 (dep4) | 32 | PASS | 1,384 | 22.11 | 759 | 22.20 |
| 2180820 | dg-dpep-cc32 (tp4) | 32 | PASS | 1,389 | 22.10 | 861 | 22.32 |
| 2180824 | dg-dpep-cc64 | 64 | PASS | 2,548 | 23.92 | 913 | 24.13 |

### Jobs Still Running (as of 2026-04-05 07:30 PDT)

These jobs have passed CUDA graph capture and completed warmup benchmarks. Higher-concurrency benchmark phases are still in progress.

| Job ID | Config | cc | CUDA Graph | Throughput (tok/s) | Median TPOT (ms) | Status |
|--------|--------|----|------------|--------------------|----|--------|
| 2180825 | dg-dpep-cc128 | 128 | PASS | 4,576 (warmup) | 26.41 | Running cc128 saturated benchmark |
| 2180827 | dg-dpep-cc512 | 512 | PASS | 8,815 (warmup) | 43.45 | Running cc512 saturated benchmark |
| 2180828 | dg-dpep-cc1024 | 1024 | PASS | 8,278 (warmup) | 84.56 | Running cc1024 saturated benchmark |

### Failed Job (Infrastructure, Unrelated)

| Job ID | Config | cc | Failure | Cause |
|--------|--------|----|---------|-------|
| 2180826 | dg-dpep-cc256 | 256 | FAIL | ZMQ port conflict (`Address already in use: tcp://127.0.0.1:30237`) -- infrastructure issue, not related to this fix |

## 3. Summary

- **Fix verified**: cc32 deadlock is resolved. Both dep4 and tp4 topologies pass.
- **No regression**: cc4, cc8, cc16, cc32, cc64 all completed with normal performance. cc128, cc512, cc1024 passed CUDA graph capture and warmup benchmarks (higher-concurrency benchmarks still running).
- **One infra failure**: cc256 (Job 2180826) failed due to ZMQ port conflict, unrelated to the DeepGEMM memory fix.
- **Throughput scales as expected**: 224 tok/s (cc4) -> 8,815 tok/s (cc512), consistent with expected scaling behavior.
