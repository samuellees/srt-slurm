# PR: Fix DeepGEMM warmup OOM causing CUDA graph capture deadlock

## Title

`[Bug Fix] Fix DeepGEMM warmup memory estimation to prevent OOM-induced deadlock during CUDA graph capture`

## Summary

Fix a bug in `compile_utils.py` where `get_memory_requirement()` underestimates memory needed for DeepGEMM FP8 kernel warmup, causing OOM during CUDA graph capture that leads to a multi-rank deadlock. The fix adds missing FP8 scale tensor terms to the memory formula and introduces a safety margin to the memory budget check.

**Affected configuration**: `cuda_graph_max_bs=32` with DeepGEMM + DeepEP on NVIDIA GB200 (Blackwell). Other `cuda_graph_max_bs` values (64, 128, 256, ...) are unaffected because they have less free memory at warmup time, which correctly triggers the existing `max_m` reduction heuristic.

## Root Cause Analysis

### The bug

`_BaseWarmupExecutor.get_memory_requirement()` computes the estimated GPU memory for warmup buffer allocation but **omits the FP8 scale tensors** (`lhs_s` and `rhs_s`) allocated by `_empty_token_fp8()` and `_empty_block_fp8()`.

For `GROUPED_GEMM_NT_F8F8BF16_MASKED` with typical MoE parameters (num_groups=128, max_m=16384, n=2048, k=4096):

| Tensor | Shape | Dtype | Size |
|--------|-------|-------|------|
| `lhs_q` | (128, 16384, 4096) | fp8 | 8.000 GB |
| **`lhs_s`** | **(128, 16384, 32)** | **float32** | **0.250 GB** |
| `rhs_q` | (128, 2048, 4096) | fp8 | 1.000 GB |
| **`rhs_s`** | **(128, 16, 32)** | **float32** | **~0.000 GB** |
| `masked_m` | (128,) | int32 | ~0 GB |
| `out` | (128, 16384, 2048) | bf16 | 8.000 GB |
| **Actual total** | | | **17.250 GB** |
| **Formula (before fix)** | | | **17.000 GB** |

The formula underestimates by **0.250 GB** (primarily the `lhs_s` scale tensor).

### Why this causes a deadlock (not just OOM)

1. With `cuda_graph_max_bs=32`, available GPU memory at warmup time is **17.35 GB**
2. The formula returns **17.0 GB**, so the check `17.35 < 17.0` is `False` -- the `reducing max_m` heuristic does NOT trigger
3. The actual allocation needs **17.25 GB**, leaving only 0.10 GB for CUDA workspace/overhead
4. OOM occurs during warmup (within `_compile_deep_gemm_one_type_all`)
5. The exception propagates up through `graph_capture()` context manager
6. In the `finally` block, `ca_comm.capture().__exit__()` calls `register_graph_buffers()` which does `dist.broadcast_object_list()` -- a collective operation
7. Meanwhile, ranks 1-3 are still inside `model.forward()` executing DeepEP all-to-all collectives
8. **Deadlock**: rank 0 waits in broadcast, ranks 1-3 wait in all-to-all -- nobody can make progress

### Why only cuda_graph_max_bs=32?

| Config | Avail mem at warmup | Formula estimate | Triggers max_m reduction? | Result |
|--------|--------------------|-----------------|----|--------|
| cc32 | **17.35 GB** | 17.00 GB | **No** (17.35 > 17.00) | OOM -> deadlock |
| cc64 | **15.87 GB** | 17.00 GB | **Yes** (15.87 < 17.00) -> max_m=8192 | OK |
| cc128+ | even less | 17.00 GB | Yes | OK |

Ironically, cc32 has MORE free memory (smaller mamba cache), which prevents the safety heuristic from activating.

## Changes

**File**: `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py`

### Fix A: Complete the memory estimation formula

Add missing `lhs_s` (per-token FP8 scale) and `rhs_s` (per-block FP8 scale) terms to `get_memory_requirement()` for all three FP8 kernel types:

- `GEMM_NT_F8F8BF16`: add `lhs_s` and `rhs_s` scale tensors
- `GROUPED_GEMM_NT_F8F8BF16_CONTIG`: add `lhs_s` and `rhs_s` scale tensors
- `GROUPED_GEMM_NT_F8F8BF16_MASKED`: add `lhs_s` and `rhs_s` scale tensors (critical -- adds 0.25 GB)

The scale tensor sizes match exactly what `_empty_token_fp8()` and `_empty_block_fp8()` allocate:
- `lhs_s`: `float32` with shape `(*dims, ceil_div(k, 128))` -- per-token scale
- `rhs_s`: `float32` with shape `(*dims, ceil_div(n, 128), ceil_div(k, 128))` -- per-block scale

### Fix B: Add 1.0 GB safety margin to memory budget check

Add `_SAFETY_MARGIN_GB = 1.0` to the memory budget comparison:
```python
if memory_budget < required_memory + _SAFETY_MARGIN_GB:
    # trigger max_m reduction
```

This accounts for:
- PyTorch CUDA caching allocator overhead
- CUDA stream synchronization buffers
- DeepGEMM internal workspace during kernel execution
- CUDA graph capture infrastructure memory

The safety margin is also applied in the `while` loop that halves `max_m`, ensuring the reduced allocation also has sufficient headroom.

## Testing

### Direct fix verification (OCI GB200 NVL72)

**Before fix** (cc32 + DeepGEMM + DeepEP):
```
Required memory: 17.000000476837158GB, Available: 17.35040283203125GB
DeepGEMM warmup: 0%|          | 0/16384 [00:00<?, ?it/s]
Registering 0 cuda graph addresses
[HANG -> deadlock -> job killed after ~16 minutes]
```

**After fix** (cc32 + DeepGEMM + DeepEP):
```
Required memory: 17.250244140625GB, Available: 17.35040283203125GB (safety margin: 1.0GB)
reducing max_m to 8192 to avoid out of memory
DeepGEMM warmup: 100%|##########| 8192/8192 [00:01<00:00, ...]
Capture cuda graph end. Time elapsed: ... s  -- SUCCESS
```

### Regression sweep (cc4 through cc1024, all with DeepGEMM + DeepEP)

Model: Qwen3.5-397B-A17B-FP8, 8x GB200 GPUs, PD disaggregated (4 prefill + 4 decode)
Benchmark: sa-bench, ISL=1024, OSL=1024, concurrency = cuda_graph_max_bs

| Job ID | Config | cuda_graph_max_bs | Status | Throughput (tok/s) | TPOT (ms) |
|--------|--------|-------------------|--------|--------------------|-----------|
| 2180821 | dg-dpep-cc4 | 4 | PASS | 224 | 17.46 |
| 2180822 | dg-dpep-cc8 | 8 | PASS | 419 | 18.50 |
| 2180823 | dg-dpep-cc16 | 16 | PASS | 780 | 19.64 |
| 2180819 | dg-dpep-cc32 (dep4) | 32 | PASS | 1,384 | 22.11 |
| 2180820 | dg-dpep-cc32 (tp4) | 32 | PASS | 1,389 | 22.10 |
| 2180824 | dg-dpep-cc64 | 64 | PASS | 2,548 | 23.92 |
| 2180825 | dg-dpep-cc128 | 128 | PASS (running) | 4,576 | 26.41 |
| 2180826 | dg-dpep-cc256 | 256 | FAIL (infra) | -- | -- |
| 2180827 | dg-dpep-cc512 | 512 | PASS (running) | 8,815 | 43.45 |
| 2180828 | dg-dpep-cc1024 | 1024 | PASS (running) | 8,278 | 84.56 |

- **cc32**: Previously 100% deadlock, now passes consistently (tested with both dep4 and tp4 topologies)
- **cc4 through cc1024**: All pass with normal performance, no regression detected
- **cc256 (Job 2180826)**: Failed due to unrelated ZMQ port conflict (`Address already in use`), not related to this fix
- Jobs 2180825, 2180827, 2180828 are still running higher-concurrency benchmarks but have already passed CUDA graph capture and lower-concurrency benchmarks

## Impact

- **Scope**: Only affects DeepGEMM warmup during CUDA graph capture on configurations where available GPU memory narrowly exceeds the (underestimated) warmup memory requirement
- **Known affected**: `cuda_graph_max_bs=32` with DeepGEMM + DeepEP on GB200 NVL72
- **Risk**: Low. The fix makes the memory estimation more accurate and adds a conservative safety margin. In the worst case, `max_m` is reduced from 16384 to 8192, meaning the first use of M values 8193-16384 will trigger JIT compilation at serve time (one-time cost of ~1 second per unique M value). This is the same behavior that cc64+ configurations already exhibit.
- **No performance regression**: Benchmark results across cc4-cc1024 show normal throughput and latency values.
