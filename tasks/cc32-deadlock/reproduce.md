# Reproducing the cc32 DeepGEMM Warmup Deadlock (SGLang)

## Bug Summary

`get_memory_requirement()` in `compile_utils.py` omits FP8 scale tensor memory (~0.25 GB), causing the `max_m` reduction heuristic to not trigger when `cuda_graph_max_bs=32`. The warmup allocator then OOMs, and the resulting exception causes a collective operation mismatch across TP ranks, leading to a deadlock (NCCL hang).

## Environment Requirements

| Requirement | Value |
|-------------|-------|
| GPU type | NVIDIA GB200 (Blackwell), 96 GB HBM3e per GPU |
| GPU count | 4 GPUs on a single node (one NVL72 tray) |
| Model | Qwen3.5-397B-A17B-FP8 (`/home/lsam/lustre/models/Qwen/Qwen3.5-397B-A17B-FP8`) |
| Container | `lmsysorg/sglang:v0.5.9-cu129-arm64` |
| SGLang version | Main branch **without** the `compile_utils.py` fix (pre-fix commit) |
| DeepEP | Required (provides the all-to-all collectives that participate in the deadlock) |

### Why this specific model?

The bug requires all of these conditions simultaneously:
1. A model with a large MoE layer that uses DeepGEMM `GROUPED_GEMM_NT_F8F8BF16_MASKED` kernel
2. MoE parameters that produce warmup memory ~17 GB (num_groups=128, max_m=16384, n=2048, k=4096)
3. Available GPU memory at warmup time of ~17.35 GB (just above the underestimate of 17.0 GB, but below the actual need of 17.25 GB)

Qwen3.5-397B-A17B-FP8 with EP4 on 4xGB200 hits this exact sweet spot. The model has 512 MoE experts; with EP4 each GPU handles 128 experts (num_groups=128).

## Reproduction Steps

### Step 1: Allocate a GB200 node (OCI)

```bash
srun -A coreai_devtech_all -p batch --nodes=1 --gpus-per-node=4 --time=04:00:00 --pty bash
```

### Step 2: Enter the container

From another terminal (or a tmux pane), using the allocated job ID:

```bash
JOBID=<your_job_id>
LUSTRE=/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/lsam

srun --overlap --jobid=${JOBID} --gpus-per-node=4 \
  --container-image=lmsysorg/sglang:v0.5.9-cu129-arm64 \
  --container-mounts=${LUSTRE}:${LUSTRE},${LUSTRE}:/home/lsam/lustre,${LUSTRE}:/root/lustre,/home/lsam/.ssh:/root/.ssh,/home/lsam/.deep_gemm:/root/.deep_gemm \
  --container-writable \
  --pty bash
```

### Step 3: Install SGLang from source (UNFIXED version)

Inside the container, install SGLang from the **upstream main branch** (without the fix):

```bash
# Install DeepEP (required for the all-to-all backend)
cd /sgl-workspace/DeepEP
NVSHMEM_DIR=/usr/local/lib/python3.12/dist-packages/nvidia/nvshmem
ln -sf libnvshmem_host.so.3 ${NVSHMEM_DIR}/lib/libnvshmem_host.so
# For Qwen3.5 (topk=10), patch kNumMaxTopK to 16
sed -i 's/kNumMaxTopK[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopK = 16/g' csrc/kernels/internode_ll.cu
sed -i 's/kNumMaxTopk[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopk = 16/g' csrc/kernels/internode_ll.cu
TORCH_CUDA_ARCH_LIST=10.0 NVSHMEM_DIR=${NVSHMEM_DIR} pip install -e . --no-build-isolation

# Install SGLang from upstream main (UNFIXED)
cd /sgl-workspace
git clone https://github.com/sgl-project/sglang.git sglang-repro
cd sglang-repro
# Checkout the version just before the fix was merged, or use main if fix is not yet merged
pip uninstall -y flashinfer-python flashinfer-cubin flashinfer-jit-cache
pip install -e python --no-build-isolation
```

### Step 4: Set environment variables

```bash
export NCCL_MNNVL_ENABLE=1
export NCCL_CUMEM_ENABLE=1
export MC_FORCE_MNNVL=1
export PYTHONUNBUFFERED=1
export TORCH_DISTRIBUTED_DEFAULT_TIMEOUT=1800
export SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256
```

### Step 5: Launch the server (this will deadlock)

```bash
python3 -m sglang.launch_server \
  --model-path /home/lsam/lustre/models/Qwen/Qwen3.5-397B-A17B-FP8 \
  --served-model-name Qwen/Qwen3.5-397B-A17B-FP8 \
  --quantization fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --expert-parallel-size 4 \
  --enable-dp-attention \
  --moe-dense-tp-size 1 \
  --moe-runner-backend deep_gemm \
  --moe-a2a-backend deepep \
  --deepep-mode low_latency \
  --ep-dispatch-algorithm static \
  --attention-backend trtllm_mha \
  --page-size 64 \
  --disable-radix-cache \
  --mem-fraction-static 0.85 \
  --max-running-requests 32 \
  --cuda-graph-max-bs 32 \
  --context-length 4096 \
  --chunked-prefill-size 4096 \
  --mamba-scheduler-strategy no_buffer \
  --mamba-track-interval 128 \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size 32 \
  --log-level info \
  --watchdog-timeout 1000000 \
  --host 0.0.0.0 \
  --port 30000
```

**Note on `--enable-dp-lm-head` and `--data-parallel-size`**: In the original reproduction (PD disaggregated decode worker), these were set to `--data-parallel-size 4 --enable-dp-lm-head`. For a standalone aggregated server on 4 GPUs with TP4+EP4, DP is implicitly 1. If the available memory at warmup time is different from 17.35 GB with DP=1, you may need to adjust `--mem-fraction-static` (try values between 0.80 and 0.90) to land in the narrow vulnerable window.

### Alternative: Minimal reproduction (fewer flags)

The critical flags are:

```bash
python3 -m sglang.launch_server \
  --model-path /home/lsam/lustre/models/Qwen/Qwen3.5-397B-A17B-FP8 \
  --quantization fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --expert-parallel-size 4 \
  --moe-runner-backend deep_gemm \
  --moe-a2a-backend deepep \
  --deepep-mode low_latency \
  --disable-radix-cache \
  --mem-fraction-static 0.85 \
  --max-running-requests 32 \
  --cuda-graph-max-bs 32 \
  --mamba-scheduler-strategy no_buffer \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size 32 \
  --watchdog-timeout 1000000
```

If the deadlock does not trigger, adjust `--mem-fraction-static` to change how much memory is allocated for KV cache vs. left free for warmup. The target is ~17.35 GB free at warmup time (between the underestimate of 17.0 GB and the actual need of 17.25 GB).

## Expected Behavior (Deadlock)

When the bug triggers, the log output will show:

```
Required memory for warmup: 17.000000476837158GB, Available memory: 17.35040283203125GB
DeepGEMM warmup:   0%|          | 0/16384 [00:00<?, ?it/s]
Registering 0 cuda graph addresses
```

Then the process **hangs indefinitely** (no further output). After the NCCL timeout (default 1800 seconds), you will see:

```
torch.distributed.DistBackendError: NCCL error: timeout
```

Or the process may simply hang until killed. The deadlock lasts ~16 minutes before NCCL timeout or external job kill.

**Key indicators of the bug:**
1. The log says `Required memory: 17.0 GB, Available: 17.35 GB` -- no "reducing max_m" message appears
2. The warmup progress bar shows 0% and never advances
3. `Registering 0 cuda graph addresses` appears immediately (the capture was aborted by OOM)
4. The process hangs forever after that

### Comparison: Fixed behavior (after patch)

```
Required memory for warmup: 17.250244140625GB, Available memory: 17.35040283203125GB (safety margin: 1.0GB)
reducing max_m to 8192 to avoid out of memory
DeepGEMM warmup: 100%|##########| 8192/8192 [00:01<00:00, ...]
Capture cuda graph end. Time elapsed: ... s
```

The fix makes the safety heuristic trigger (17.35 < 17.25 + 1.0), reducing max_m from 16384 to 8192, and warmup succeeds.

## Why cc32 Specifically Triggers It

### Memory math

The GROUPED_GEMM_NT_F8F8BF16_MASKED warmup allocates these tensors (num_groups=128, max_m=16384, n=2048, k=4096):

| Tensor | Shape | Dtype | Size |
|--------|-------|-------|------|
| `lhs_q` | (128, 16384, 4096) | fp8 | 8.000 GB |
| `lhs_s` (MISSING from estimate) | (128, 16384, 32) | float32 | **0.250 GB** |
| `rhs_q` | (128, 2048, 4096) | fp8 | 1.000 GB |
| `rhs_s` (MISSING from estimate) | (128, 16, 32) | float32 | ~0.000 GB |
| `masked_m` | (128,) | int32 | ~0 GB |
| `out` | (128, 16384, 2048) | bf16 | 8.000 GB |
| **Actual total** | | | **17.250 GB** |
| **Formula (before fix)** | | | **17.000 GB** |

The formula underestimates by **0.250 GB** (the `lhs_s` scale tensor).

### Why larger batch sizes are unaffected

| Config | Available memory at warmup | Formula estimate | Triggers max_m reduction? | Result |
|--------|---------------------------|-----------------|---------------------------|--------|
| cc32 | **17.35 GB** | 17.00 GB | **No** (17.35 > 17.00) | OOM -> deadlock |
| cc64 | **15.87 GB** | 17.00 GB | **Yes** (15.87 < 17.00) -> max_m=8192 | OK |
| cc128+ | even less | 17.00 GB | Yes -> max_m=8192 | OK |

cc32 has **more** free memory than cc64 because `max_mamba_cache_size=32` uses less memory than `max_mamba_cache_size=64`. This extra free memory is just enough to pass the (wrong) memory check but not enough for the actual allocation. Larger batch sizes use more memory for the mamba/KV cache, leaving less free for warmup, which correctly triggers the safety heuristic.

### Deadlock mechanism

1. Rank 0 runs `_compile_deep_gemm_one_type_all()` during CUDA graph capture warmup
2. The memory check passes (17.35 > 17.0), so full max_m=16384 is attempted
3. Allocating 17.25 GB of tensors with only 17.35 GB free causes OOM (only 0.10 GB headroom for CUDA overhead)
4. The OOM exception propagates up through `graph_capture()` context manager
5. In the `finally` block, `ca_comm.capture().__exit__()` calls `register_graph_buffers()` which does `dist.broadcast_object_list()` -- a collective operation
6. Meanwhile, ranks 1-3 are still executing the model forward pass with DeepEP all-to-all collectives
7. **Deadlock**: rank 0 waits in broadcast, ranks 1-3 wait in all-to-all -- nobody can progress

## Verified Reproduction Evidence

Three independent runs on OCI GB200, all deadlocked identically:

| Job ID | Config | Result |
|--------|--------|--------|
| 2177831 | dep4-dep4-dg-dpep-cc32 | DEADLOCK (hung ~16 min) |
| 2177832 | tp4-dep4-dg-dpep-cc32 | DEADLOCK |
| 2177569 | dep4-dep4-dg-dpep-cc32 | DEADLOCK |

After applying the fix, two independent runs passed:

| Job ID | Config | Result |
|--------|--------|--------|
| 2180819 | dep4-dep4-dg-dpep-cc32 | PASS |
| 2180820 | tp4-dep4-dg-dpep-cc32 | PASS |

## Bug Location

**File**: `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py`

- **Lines 233-239** (before fix): `get_memory_requirement()` for `GROUPED_GEMM_NT_F8F8BF16_MASKED` omits `lhs_s` and `rhs_s` FP8 scale tensors
- **Lines 177-190** (before fix): The memory budget comparison `if memory_budget < required_memory` has no safety margin

## Notes

- The reproduction requires an **unfixed** SGLang. If the upstream PR has been merged, you need to check out a commit before the merge.
- The deadlock is deterministic on GB200 with these parameters -- it triggers 100% of the time in the tested configuration.
- The model must use DeepGEMM (`--moe-runner-backend deep_gemm`) AND DeepEP (`--moe-a2a-backend deepep`). Without DeepEP, there are no all-to-all collectives during the forward pass, so the collective mismatch deadlock cannot occur. Without DeepGEMM, the warmup OOM does not happen.
- If memory conditions differ slightly on your hardware (e.g., different firmware, driver version), tune `--mem-fraction-static` to achieve ~17.35 GB free at warmup. Monitor the log for the "Available memory" value and adjust accordingly.
