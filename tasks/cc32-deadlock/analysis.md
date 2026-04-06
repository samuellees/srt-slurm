# cc32 DeepGEMM + DeepEP CUDA Graph Deadlock Analysis

## Summary

The deadlock is caused by a **GROUPED_GEMM DeepGEMM warmup OOM** during CUDA graph capture, which triggers an **exception-induced collective operation mismatch** between TP ranks. The root cause is a narrow memory margin that prevents the memory reduction heuristic from activating.

## Evidence

### Reproduction consistency
Three separate cc32+dg+dpep runs all exhibit the identical failure pattern:
- Job 2177831 (dep4-dep4-dg-dpep-cc32)
- Job 2177832 (tp4-dep4-dg-dpep-cc32)
- Job 2177569 (dep4-dep4-dg-dpep-cc32) -- earlier run

### Successful comparison cases
- cc64+dg+dpep (job 2169306): completes normally
- cc32+tllmg+nodpep (job 2169321): completes normally (no DeepGEMM grouped gemm)
- cc256+dg+dpep (job 2169302): completes normally
- cc512+dg+dpep (job 2169897): completes normally

## Failure Timeline (from job 2177831 decode_w0 log)

| Time | Event |
|------|-------|
| 04:21:47.045 | `Capture cuda graph begin. avail mem=25.73 GB` |
| 04:21:47.046 | `Capture cuda graph bs [1, 2, 4, 8]` |
| 04:21:51.937 | DeepGEMM warmup: `GEMM_NT_F8F8BF16 N=20480, K=4096` -- completes OK |
| 04:21:54.726 | DeepGEMM warmup: `GEMM_NT_F8F8BF16 N=4096, K=8192` -- completes OK |
| 04:21:57.895 | DeepGEMM warmup: `GEMM_NT_F8F8BF16 N=2048, K=4096` -- completes OK |
| 04:22:00.905 | DeepGEMM warmup: `GEMM_NT_F8F8BF16 N=4096, K=1024` -- completes OK |
| 04:22:11.986 | DeepGEMM warmup: **`GROUPED_GEMM_NT_F8F8BF16_MASKED N=2048, K=4096, num_groups=128`** |
| 04:22:11.987 | `Required memory: 17.00 GB, Available: 17.35 GB` -- does NOT reduce max_m |
| 04:22:12.015 | `Registering 0 cuda graph addresses` -- capture loop aborted |
| 04:22:12 -> 04:38:09 | **HANG for ~16 minutes** |
| 04:38:09 | ETCD lease errors, job killed by Slurm |

### cc64 comparison (successful, job 2169306)

| Time | Event |
|------|-------|
| 10:44:21.199 | DeepGEMM warmup: `GROUPED_GEMM_NT_F8F8BF16_MASKED N=2048, K=4096, num_groups=128` |
| 10:44:21.199 | `Required memory: 17.00 GB, Available: 15.87 GB` |
| 10:44:21.199 | **`reducing max_m to 8192 to avoid out of memory`** |
| 10:44:22.432 | Warmup completes successfully (8192 iterations instead of 16384) |
| 10:44:29.888 | `Registering 0 cuda graph addresses` |
| 10:44:30.132 | `Capture cuda graph end. Time elapsed: 33.61 s` -- SUCCESS |

## Root Cause Analysis

### 1. Where exactly does it hang?

The hang occurs **after** `register_graph_buffers()` completes on rank 0, during the `dist.broadcast_object_list()` collective in `custom_all_reduce.py:247`. Rank 0 exits the capture loop early due to an exception, while ranks 1-3 are still executing the model forward pass (which involves NCCL all-to-all operations for DeepEP). The ranks are stuck in mismatched collective operations.

Code path:
```
CudaGraphRunner.__init__()
  -> self.capture()
    -> graph_capture() context enter
      -> _capture_one_stream()
        -> capture_one_batch_size(bs=8)
          -> run_once()  [warmup pass]
            -> model.forward()
              -> deep_gemm_execution_hook()
                -> _compile_deep_gemm_one_type_all()  [RANK 0 ONLY]
                  -> _GroupedMaskedWarmupExecutor.__init__()  --> OOM HERE
    -> graph_capture() context exit [on rank 0 due to exception]
      -> ca_comm.capture().__exit__()
        -> register_graph_buffers()
          -> dist.broadcast_object_list()  --> DEADLOCK (ranks 1-3 not here)
```

### 2. Is it DeepGEMM, DeepEP, or their interaction?

**It is primarily a DeepGEMM issue**, specifically the GROUPED_GEMM warmup memory estimation. DeepEP contributes indirectly because:
- The forward pass includes all-to-all collective operations (DeepEP dispatch/combine)
- When rank 0 exits the capture loop abnormally, the other ranks are stuck waiting for rank 0 to participate in these collective operations
- The deadlock is between rank 0 trying to do `dist.broadcast_object_list` (in register_graph_buffers cleanup) and ranks 1-3 trying to do NCCL all-to-all (in the model forward pass)

### 3. Is it NCCL/communication deadlock or CUDA resource exhaustion?

**Both.** The trigger is CUDA memory exhaustion (OOM during GROUPED_GEMM warmup buffer allocation), and the consequence is a NCCL/distributed collective mismatch deadlock.

### 4. Why only cc32 and not cc64/cc256/cc512?

The key is the **memory margin during GROUPED_GEMM warmup**:

| Config | cuda_graph_max_bs | max_mamba_cache_size | KV Cache tokens | Avail mem at warmup | Required | Triggers reduction? |
|--------|-------------------|---------------------|-----------------|---------------------|----------|-------------------|
| cc32   | 32                | 24                  | 3,205,120       | **17.35 GB**        | 17.00 GB | **NO** (17.35 > 17.00) |
| cc64   | 64                | 48                  | 3,154,240       | **15.87 GB**        | 17.00 GB | **YES** (15.87 < 17.00) |
| cc256  | 256               | ~192                | fewer           | much less           | 17.00 GB | YES |
| cc512  | 512               | ~384                | fewer           | much less           | 17.00 GB | YES |

**cc32 has the smallest `max_mamba_cache_size` (24 vs 48/etc), leaving MORE free GPU memory.** This causes the GROUPED_GEMM warmup memory check to pass (17.35 > 17.0), so it attempts the full 16384 max_m allocation (~17 GB). The allocation either:
- Fails silently due to CUDA graph pool reservations / fragmentation / internal overhead
- Succeeds but the subsequent kernel execution fails

In all other configs, less memory is available (larger mamba cache eats more GPU memory), so the safety heuristic (`reducing max_m to 8192`) kicks in, and the warmup uses only ~8.5 GB.

## The Bug in Detail

In `compile_utils.py:_compile_deep_gemm_one_type_all()` (line 166-190):

```python
memory_budget = get_available_gpu_memory(device="cuda", gpu_id=0)
max_m = max(m_list)  # = 16384
required_memory = _BaseWarmupExecutor.get_memory_requirement(...)  # = 17.0 GB
if memory_budget < required_memory:  # 17.35 < 17.0 is FALSE
    # Reduction logic NOT triggered
    ...
```

The memory estimate (17.0 GB) does not account for:
1. Scale tensor allocations (small but nonzero)
2. CUDA internal overhead / alignment / fragmentation
3. Memory reserved by the CUDA graph capture stream
4. PyTorch allocator overhead

With only 0.35 GB margin, the actual allocation of ~17 GB tensors fails.

## Proposed Fix Direction

The fix should be in `compile_utils.py:_compile_deep_gemm_one_type_all()`:

**Option A (conservative):** Add a safety margin to the memory check:
```python
SAFETY_MARGIN_GB = 1.0  # or more
if memory_budget < required_memory + SAFETY_MARGIN_GB:
    # trigger reduction
```

**Option B (robust):** Wrap the executor creation in a try/except for OOM and retry with reduced max_m:
```python
try:
    executor = _BaseWarmupExecutor.create(...)
except torch.cuda.OutOfMemoryError:
    max_m = max_m // 2
    m_list = [m for m in m_list if m <= max_m]
    executor = _BaseWarmupExecutor.create(...)
```

**Option C (defensive):** Add a collective-safe error handling in the cuda graph capture path so that if any rank fails, all ranks exit the capture cleanly.

## Files Involved

- `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py` -- warmup memory check (line 177), the primary bug location
- `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/model_executor/cuda_graph_runner.py` -- capture flow (line 1013-1024), warmup runs + graph capture
- `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py` -- register_graph_buffers (line 229), collective in finally block
- `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/distributed/parallel_state.py` -- graph_capture context (line 1559), nested context managers

## Fail Logs Analyzed

- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177831_dep4-dep4-dg-dpep-cc32_fail/logs/nvl72120-T18_decode_w0.out`
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177832_tp4-dep4-dg-dpep-cc32_fail/logs/nvl72044-T18_decode_w0.out`
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177569_dep4-dep4-dg-dpep-cc32_fail/logs/nvl72147-T06_decode_w0.out`
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2169306_dep4-dep4-dg-dpep-cc64_pass/logs/nvl72125-T14_decode_w0.out` (comparison)
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2169321_dep4-dep4-tllmg-nodpep-cc32_pass/logs/nvl72154-T13_decode_w0.out` (comparison)
