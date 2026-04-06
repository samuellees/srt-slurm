# cc32 CUDA Graph Deadlock: Deep Analysis with Code and Log Evidence

## 1. `reducing max_m` Heuristic: Exact Code Logic

**File:** `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py`

### Memory estimation function (lines 223-244)

`_BaseWarmupExecutor.get_memory_requirement()` computes the estimated memory for warmup buffer allocation. For `GROUPED_GEMM_NT_F8F8BF16_MASKED` (lines 233-239):

```python
return (
    num_groups * max_m * k          # lhs_q (fp8, 1 byte)
    + num_groups * n * k            # rhs_q (fp8, 1 byte)
    + num_groups * 4                # masked_m (int32)
    + num_groups * max_m * n * 2    # out (bf16, 2 bytes)
) / _GB
```

With num_groups=128, max_m=16384, n=2048, k=4096, this yields exactly **17.0 GB**.

### The safety heuristic (lines 166-190)

```python
memory_budget = get_available_gpu_memory(device="cuda", gpu_id=0)       # line 167
max_m = max(m_list)  # = 16384                                          # line 170
required_memory = _BaseWarmupExecutor.get_memory_requirement(...)        # line 171-173
if memory_budget < required_memory:                                     # line 177
    while (
        _BaseWarmupExecutor.get_memory_requirement(...) > memory_budget
        and max_m > 4096
    ):
        max_m = max_m // 2                                              # line 186
    m_list = [m for m in m_list if m <= max_m]                          # line 190
```

The heuristic halves `max_m` repeatedly (from 16384 -> 8192 -> 4096) until `get_memory_requirement()` returns a value below `memory_budget`, or `max_m` reaches 4096. This reduces the set of M values to warm up, using smaller buffers.

### BUG: The formula omits scale tensors

The `get_memory_requirement()` formula only accounts for the main data tensors. It **omits the FP8 scale tensors** allocated by `_empty_token_fp8()` and `_empty_block_fp8()`.

The actual `_GroupedMaskedWarmupExecutor.__init__()` (lines 306-312) allocates:

| Tensor | Shape | Dtype | Size |
|--------|-------|-------|------|
| `lhs_q` | (128, 16384, 4096) | fp8 | 8.000 GB |
| **`lhs_s`** | **(128, 16384, 32)** | **float32** | **0.250 GB** |
| `rhs_q` | (128, 2048, 4096) | fp8 | 1.000 GB |
| **`rhs_s`** | **(128, 16, 32)** | **float32** | **0.000244 GB** |
| `masked_m` | (128,) | int32 | ~0 GB |
| `out` | (128, 16384, 2048) | bf16 | 8.000 GB |
| **Total (actual)** | | | **17.250 GB** |
| **Total (formula)** | | | **17.000 GB** |

The formula underestimates by **0.250 GB** (the `lhs_s` scale tensor for 128 groups x 16384 tokens x ceil_div(4096, 128) blocks x 4 bytes).

## 2. Why cc32 Does Not Trigger but cc64 Does

### Log evidence

**cc32 (Job 2177831, FAIL):**
```
04:22:11.987 Required memory for warmup: 17.000000476837158GB, Available memory: 17.35040283203125GB
```
Condition: `17.35 < 17.00` is **FALSE** -> heuristic NOT triggered -> attempts full 16384 max_m

**cc64 (Job 2169306, PASS):**
```
10:44:21.199 Required memory for warmup: 17.000000476837158GB, Available memory: 15.86602783203125GB
```
```
10:44:21.199 Available memory 15.86602783203125GB is less than required memory 17.000000476837158GB for warmup, reducing max_m to 8192 to avoid out of memory
```
Condition: `15.87 < 17.00` is **TRUE** -> heuristic triggered -> max_m halved to 8192 -> only 9.0 GB needed

### Why the memory difference?

| Metric | cc32 | cc64 |
|--------|------|------|
| `cuda_graph_max_bs` | 32 | 64 |
| `max_mamba_cache_size` | 24 | 48 |
| KV cache tokens reserved | more | fewer |
| Avail mem at warmup start | 25.73 GB | 24.25 GB |
| Avail mem at GROUPED_GEMM warmup | **17.35 GB** | **15.87 GB** |
| Required (formula) | 17.00 GB | 17.00 GB |
| Triggers reduction? | **NO** | **YES** |

cc64 has a larger `max_mamba_cache_size` (48 vs 24), which consumes more GPU memory for Mamba state caching. Additionally, cc64 captures more batch sizes `[1, 2, 4, 8, 12, 16]` vs cc32's `[1, 2, 4, 8]`, and by the time GROUPED_GEMM warmup runs (during the bs=8 or bs=16 capture warmup pass), more memory has already been consumed by prior warmup allocations.

The ironic result: **cc32 has MORE free memory at warmup time, which causes the safety heuristic to NOT trigger, leading to failure.** cc64's tighter memory budget actually saves it.

## 3. The Exact Error in cc32

### What the log shows

From Job 2177831, lines 1791-1795:

```
04:22:11.987  Required memory for warmup: 17.000000476837158GB, Available memory: 17.35040283203125GB
              DeepGEMM warmup:   0%|          | 0/16384 [00:00<?, ?it/s]
              Capturing batches (bs=8 avail_mem=25.73 GB):   0%|          | 0/4 [00:24<?, ?it/s]
04:22:12.015  Registering 0 cuda graph addresses
```

### What this means

1. The memory check passes (17.35 > 17.00), no reduction triggered.
2. The `_GroupedMaskedWarmupExecutor` constructor is called (line 193-195).
3. The tqdm progress bar appears at 0% -- this means the executor constructor **succeeded** (the `for m in tqdm(m_list)` loop at line 200 was reached).
4. But 0 iterations completed -- the first `executor.execute(m=1)` call (line 201) or a subsequent step raised an exception.
5. The entire capture loop aborted. The "Registering 0 cuda graph addresses" (line 1795) appears just **28 milliseconds** after the warmup started, with 0 graphs captured.

### The probable error type

The error is a **`RuntimeError` (CUDA OOM)** that occurs either:
- During `executor.execute(m=1)` when `deep_gemm.fp8_m_grouped_gemm_nt_masked()` tries to allocate internal workspace, OR
- During a secondary allocation not accounted for.

The actual allocation needs 17.25 GB (with scale tensors), leaving only **0.10 GB** (17.35 - 17.25) for:
- PyTorch CUDA caching allocator overhead
- CUDA stream synchronization buffers
- DeepGEMM internal workspace during kernel execution
- Any CUDA graph capture infrastructure

This margin is insufficient. The error is caught by the `try/except RuntimeError` at `cuda_graph_runner.py:643-649`, but the deadlock occurs BEFORE that catch -- during the `graph_capture()` context manager's `finally` cleanup.

### Why no traceback in the log?

The exception is caught cleanly. The `try/except` at line 643 wraps it as a new `Exception`, but by this point the process is already deadlocked in `register_graph_buffers()`, so the re-raised exception is never logged.

## 4. The Complete Deadlock Chain

### Step-by-step trace

```
RANK 0 (first rank on node)                    RANKS 1-3
====================================           ====================================
CudaGraphRunner.__init__() [line 643]          CudaGraphRunner.__init__() [line 643]
  try:                                           try:
    self.capture()                                 self.capture()
      with graph_capture():   [line 799]             with graph_capture():   [line 799]
        # Enters ca_comm.capture()                     # Enters ca_comm.capture()
        # (custom_all_reduce.py:177)                   # (custom_all_reduce.py:177)
        _capture_one_stream()                          _capture_one_stream()
          for bs in [8,4,2,1]: [reversed]                for bs in [8,4,2,1]:
            barrier() [line 1015]                          barrier() [line 1015]
            run_once() [line 1016]                         run_once() [line 1016]
              forward()                                      forward()
                deep_gemm_execution_hook()                     deep_gemm_execution_hook()
                  _maybe_compile_..()                            # _DO_COMPILE_ALL=False
                    _compile_deep_gemm_..()                      # -> skips compilation
                      executor = create(...)                      # continues forward()
                      # 17.25GB allocated OK
                      for m in tqdm(m_list):
                        executor.execute(m=1)
                        # -> OOM! RuntimeError!
                        #                                    # model includes DeepEP
                  # Exception propagates up                  # all-to-all collectives
                                                             # RANKS 1-3 BLOCKED HERE
                                                             # waiting for rank 0 to
                                                             # participate in all-to-all
                                                             #
      # Exception exits graph_capture()                      #
      # context manager's __exit__                           #
      #                                                      #
      # ca_comm.capture().__exit__() runs                    #
      # [custom_all_reduce.py:186-189]                       #
      #   self.register_graph_buffers()                      #
      #     dist.broadcast_object_list()                     #
      #     [custom_all_reduce.py:247]                       #
      #                                                      #
      # RANK 0 BLOCKED HERE                                  # RANKS 1-3 BLOCKED HERE
      # waiting for ranks 1-3                                # waiting for rank 0
      # in broadcast_object_list                             # in DeepEP all-to-all
      #                                                      #
      # ============= DEADLOCK =============                 #
```

### Key code locations

| Step | File | Line | What happens |
|------|------|------|-------------|
| 1 | `cuda_graph_runner.py` | 799 | `with graph_capture()` enters nested context managers including `ca_comm.capture()` |
| 2 | `cuda_graph_runner.py` | 1015-1016 | Warmup pass: `barrier()` + `run_once()` |
| 3 | `compile_utils.py` | 177 | Memory check: `17.35 < 17.00` = False, no reduction |
| 4 | `compile_utils.py` | 193-195 | `_GroupedMaskedWarmupExecutor.__init__()` allocates 17.25 GB |
| 5 | `compile_utils.py` | 200-201 | `executor.execute(m=1)` raises RuntimeError (OOM for workspace) |
| 6 | `custom_all_reduce.py` | 186-189 | Exception unwinds to `ca_comm.capture().__exit__()` which calls `register_graph_buffers()` |
| 7 | `custom_all_reduce.py` | 247 | `dist.broadcast_object_list()` -- rank 0 enters collective |
| 8 | (DeepEP internals) | - | Ranks 1-3 stuck in NCCL all-to-all inside `model.forward()` |
| 9 | - | - | **DEADLOCK**: rank 0 in broadcast, ranks 1-3 in all-to-all |

### Why `register_graph_buffers` runs despite the exception

`custom_all_reduce.py` line 176-189:
```python
@contextmanager
def capture(self):
    try:
        self._IS_CAPTURING = True
        yield
    finally:
        self._IS_CAPTURING = False
        if not self.disabled:
            self.register_graph_buffers()   # <-- runs in finally, always
```

The `finally` block ALWAYS executes, even when the `yield` raises an exception. This is standard Python behavior. The `register_graph_buffers()` call performs `dist.broadcast_object_list()` which is a collective operation requiring ALL ranks to participate. Since ranks 1-3 are stuck in a different collective (DeepEP all-to-all), nobody can make progress.

## 5. Recommended Fixes

### Fix A: Correct the memory estimation formula (minimal, targeted)

In `compile_utils.py`, `get_memory_requirement()` should include scale tensor sizes:

```python
elif kernel_type == DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED:
    return (
        num_groups * max_m * k                                          # lhs_q
        + num_groups * max_m * ceil_div(k, _BLOCK_SIZE) * 4            # lhs_s (MISSING)
        + num_groups * n * k                                            # rhs_q
        + num_groups * ceil_div(n, _BLOCK_SIZE) * ceil_div(k, _BLOCK_SIZE) * 4  # rhs_s (MISSING)
        + num_groups * 4                                                # masked_m
        + num_groups * max_m * n * 2                                    # out
    ) / _GB
```

This adds ~0.25 GB to the estimate, making cc32's check `17.35 < 17.25` still pass but with much less margin. So also add a safety margin:

### Fix B: Add safety margin (recommended, simple)

```python
SAFETY_MARGIN_GB = 1.0
if memory_budget < required_memory + SAFETY_MARGIN_GB:
    # trigger reduction
```

This would make cc32 trigger reduction: `17.35 < 17.00 + 1.0 = 18.00` -> TRUE.

### Fix C: Try/except around warmup with OOM retry (robust)

```python
try:
    executor = _BaseWarmupExecutor.create(kernel_type, max_m=max_m, n=n, k=k, num_groups=num_groups)
except (torch.cuda.OutOfMemoryError, RuntimeError):
    max_m = max_m // 2
    m_list = [m for m in m_list if m <= max_m]
    executor = _BaseWarmupExecutor.create(kernel_type, max_m=max_m, n=n, k=k, num_groups=num_groups)
```

### Fix D: Make register_graph_buffers safe against exceptions (defense in depth)

The `ca_comm.capture()` context manager should NOT call `register_graph_buffers()` if the body raised an exception:

```python
@contextmanager
def capture(self):
    success = False
    try:
        self._IS_CAPTURING = True
        yield
        success = True
    finally:
        self._IS_CAPTURING = False
        if not self.disabled and success:
            self.register_graph_buffers()
```

This prevents the collective-mismatch deadlock regardless of what caused the exception.

### Recommended approach

Apply **Fix B + Fix D** together:
- Fix B prevents the OOM from happening in the first place
- Fix D prevents the deadlock pattern from ever occurring again, regardless of future bugs

Fix A (correcting the formula) should also be done as a code quality improvement, but alone it's insufficient due to the thin margin.

## Appendix: Log References

### cc32 FAIL logs (all show identical pattern)
- Job 2177831: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177831_dep4-dep4-dg-dpep-cc32_fail/logs/nvl72120-T18_decode_w0.out` lines 1791-1795
- Job 2177832: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177832_tp4-dep4-dg-dpep-cc32_fail/logs/nvl72044-T18_decode_w0.out` lines 1765-1769
- Job 2177569: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2177569_dep4-dep4-dg-dpep-cc32_fail/logs/nvl72147-T06_decode_w0.out` lines 1768-1772

### cc64 PASS log (showing reduction trigger)
- Job 2169306: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2169306_dep4-dep4-dg-dpep-cc64_pass/logs/nvl72125-T14_decode_w0.out` lines 1815-1816

### Key code files
- `compile_utils.py`: `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py`
- `cuda_graph_runner.py`: `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/model_executor/cuda_graph_runner.py`
- `custom_all_reduce.py`: `/home/lsam/lustre/projects/qwen3.5/sglang/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py`
