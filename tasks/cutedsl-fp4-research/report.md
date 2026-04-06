# CuteDSL FP4 MoE + One-Sided All2All in SGLang: Research Report

## Phase 1: Code Analysis

### 1. CuteDSL FP4 MoE Architecture

**Core Implementation**: `python/sglang/srt/layers/moe/flashinfer_cutedsl_moe.py`
- Uses FlashInfer's `cute_dsl.blockscaled_gemm.grouped_gemm_nt_masked` kernel
- Operates on FP4 weights (packed uint8) with float8_e4m3 blockscales
- Two-stage computation: Gemm1 (gateup) -> SiLU+FP4Quant -> Gemm2 (down)
- Supports optional `down_sm_count` and `down_signals` for SBO (single batch overlap)
- Output precision: bfloat16

**Key Property**: CuteDSL uses a "masked" interface (`masked_m` tensor) which aligns with the DeepEP low-latency dispatch format. This is different from the standard permuted-token interface used by most other runners.

**MLIR Dependency**: CuteDSL requires `cutlass._mlir.dialects.cute` which is a custom CUTLASS MLIR build. The standard `nvidia-cutlass` pip package does NOT include it. This must be compiled from source or bundled in a container that supports CuteDSL.

### 2. MoE Runner + A2A Backend Compatibility Matrix

The SGLang MoE system has two class hierarchies:

1. **`FusedMoE`** (base): Used for `a2a=none`, `flashinfer_trtllm`, `flashinfer_cutlass`
   - Routes through `moe_runner` with `FusedOpPool` fused functions
   - Dispatch format: `StandardDispatchOutput`

2. **`DeepEPMoE`** (extends FusedMoE): Used for `a2a=deepep`, `mooncake`, `nixl`
   - Has custom `run_moe_core` handling DeepEP dispatch formats
   - Dispatch formats: `DeepEPNormalDispatchOutput`, `DeepEPLLDispatchOutput`

3. **`MoriEPMoE`** (extends FusedMoE): Used for `a2a=mori`
   - Similar to DeepEPMoE but with MoriEP-specific dispatch

**Critical Finding**: `get_moe_impl_class()` routes based on A2A backend FIRST:
- `a2a=deepep/mooncake/nixl` -> Always `DeepEPMoE`
- `a2a=mori` -> Always `MoriEPMoE`
- `a2a=none` -> `FusedMoE` (or `FlashInferFP4MoE` for TRT-LLM+NVFP4)

### 3. Detailed Compatibility Analysis

| Runner Backend        | A2A Backend | Model    | Status | Notes |
|----------------------|-------------|----------|--------|-------|
| `flashinfer_cutedsl` | `deepep`    | NVFP4    | CODE OK, NEEDS MLIR | DeepEP LL format -> `forward_flashinfer_cutedsl()` |
| `flashinfer_cutedsl` | `mooncake`  | NVFP4    | CODE OK, NEEDS MLIR | Mooncake outputs `DEEPEP_LL` format (same as DeepEP) |
| `flashinfer_cutedsl` | `nixl`      | NVFP4    | CODE OK, NEEDS MLIR | NIXL uses `DeepEPLLDispatchOutput` directly |
| `flashinfer_cutedsl` | `none`      | NVFP4    | NOT YET | PR #21339 adds this. Currently no fused_func registered. |
| `flashinfer_trtllm`  | `none`      | NVFP4    | RUNTIME CRASH | CUDA error during serving (CUBLAS_STATUS_EXECUTION_FAILED) |
| `flashinfer_trtllm`  | `none`      | FP8      | WORKS  | Via `FusedMoE` + `FusedOpPool` |
| `flashinfer_trtllm`  | `deepep`    | Any      | FAILS  | No fused_func for ("deepep", "flashinfer_trtllm") |
| `deep_gemm`          | `deepep`    | FP8      | WORKS  | Via `deprecate_flag=True` -> pre/post permute registered |
| `deep_gemm`          | `none`      | FP8      | WORKS  | Via `FusedOpPool` or non-fused runner core |

### 4. One-Sided All2All + CuteDSL Compatibility

**Mooncake (mooncake-transfer-engine)**:
- `MooncakeDispatchOutput` declares `format = DispatchOutputFormat.DEEPEP_LL`
- Has the same fields: `hidden_states`, `hidden_states_scale`, `topk_ids`, `topk_weights`, `masked_m`, `expected_m`
- Routes to `DeepEPMoE` which checks `is_flashinfer_cutedsl()` for LL format
- **Conclusion**: CuteDSL + Mooncake is compatible at the code level

**NIXL-EP**:
- `NixlEPDispatchOutput = DeepEPLLDispatchOutput` (type alias)
- Routes to `DeepEPMoE` via same path
- **Conclusion**: CuteDSL + NIXL is compatible at the code level

**Key Caveat**: Neither Mooncake nor NIXL have been explicitly tested with CuteDSL in the codebase. The compatibility is inferred from shared dispatch format types.

### 5. CuteDSL Unique Advantages

1. **Single Batch Overlap (SBO)**: CuteDSL is the only backend on Blackwell that supports `enable_combine_down_gemm_two_stream_overlap` via `down_sm_count` and `down_signals` parameters in `grouped_gemm_nt_masked`.

2. **FP4 Quantized Dispatch**: Supports pre-quantized FP4 activation dispatch (`MOE_NVFP4_DISPATCH` flag), reducing A2A communication volume by ~2x vs BF16 dispatch.

3. **Per-Expert Input Scales**: Supports both scalar and per-expert input scales (`CUTEDSL_MOE_SCALAR_INPUT_SCALE` flag).

### 6. PR #21339 Analysis

PR #21339 adds CuteDSL to the standard (non-EP) path:
- Registers `@register_fused_func("none", "flashinfer_cutedsl")`
- Creates `CuteDslFp4MoeQuantInfo` dataclass
- Routes through `FusedMoE` -> `StandardDispatcher` -> `MoeRunner` -> fused_func
- Supports EP=1 (TP-sharded) and EP=TP (partitioned + all-reduce)
- Performance: "outperforms flashinfer_cutlass but underperforms flashinfer_trtllm"

**Not yet merged** as of our branch (staging_buffer).

---

## Phase 2: Benchmark Design

### Test Matrix

| # | Config Name | Model | MoE Runner | A2A Backend | EP | Purpose |
|---|------------|-------|------------|-------------|-----|---------|
| 1 | nvfp4-cutedsl-deepep | NVFP4 | `flashinfer_cutedsl` | `deepep` (LL) | 4 | Main test: CuteDSL + DeepEP |
| 2 | nvfp4-cutedsl-deepep-sbo | NVFP4 | `flashinfer_cutedsl` | `deepep` (LL) + SBO | 4 | CuteDSL + SBO overlap |
| 3 | nvfp4-trtllm-nodpep | NVFP4 | `flashinfer_trtllm` | `none` | 4 | NVFP4 baseline (no EP A2A) |
| 4 | fp8-dg-deepep | FP8 | `deep_gemm` | `deepep` (LL) | 4 | FP8 DeepEP baseline |
| 5 | fp8-trtllm-nodpep | FP8 | `flashinfer_trtllm` | `none` | 4 | FP8 no-EP baseline |

### Invalid Combinations (excluded)

- `flashinfer_trtllm` + `deepep`: No fused_func registered for this combination
- `flashinfer_cutedsl` + `none`: Not supported until PR #21339 merges
- `deep_gemm` + NVFP4: DeepGEMM only supports FP8

### Benchmark Parameters

- Workload: ISL=1024, OSL=1024, concurrency=256
- Platform: GB200 4-GPU per node, 1P1D (1 prefill + 1 decode node)
- Dynamo frontend for disaggregated PD

---

## Phase 3: Benchmark Execution

### Job Results Summary

| Job ID | Config | Status | Throughput (tok/s) | TPOT mean (ms) | TTFT mean (ms) |
|--------|--------|--------|--------------------|-----------------|-----------------|
| 2178804 | fp8-trtllm-nodpep | SUCCESS | 8,784 | 26.1 | 2,158 |
| 2178803 | fp8-dg-deepep | SUCCESS | 7,647 | 30.3 | 2,234 |
| 2178802 | nvfp4-trtllm-nodpep | FAILED | - | - | - |
| 2178953 | nvfp4-cutedsl-deepep | FAILED | - | - | - |
| 2178993 | nvfp4-cutedsl-deepep-sbo | FAILED | - | - | - |

### Detailed Results

**FP8 + TRT-LLM + no DeepEP (Job 2178804)** -- SUCCESS
- Throughput: 8,784 tok/s
- Request throughput: 8.58 req/s
- TPOT mean: 26.1 ms
- TTFT mean: 2,158 ms
- E2E latency: 28,906 ms

**FP8 + DeepGEMM + DeepEP LL (Job 2178803)** -- SUCCESS
- Throughput: 7,647 tok/s
- Request throughput: 7.47 req/s
- TPOT mean: 30.3 ms
- TTFT mean: 2,234 ms
- E2E latency: 33,215 ms

**NVFP4 + TRT-LLM + no DeepEP (Job 2178802)** -- FAILED
- Root cause: `CUBLAS_STATUS_EXECUTION_FAILED` followed by illegal memory access
- The NVFP4 model with TRT-LLM on the disaggregated PD standard path crashes during serving

**NVFP4 + CuteDSL + DeepEP (Jobs 2178953, 2178993)** -- FAILED
- Root cause: `ModuleNotFoundError: No module named 'cutlass._mlir'`
- The container's flashinfer 0.6.6 references `cutlass._mlir.dialects.cute`, which requires CUTLASS with MLIR support built from source
- The `nvidia-cutlass` pip package (neither v3.8 nor v4.2) provides this module

### Failure Analysis

**CuteDSL MLIR Dependency Issue**:
The `flashinfer.cute_dsl` module chain imports:
```
flashinfer.cute_dsl.blockscaled_gemm
  -> flashinfer.cute_dsl.utils
    -> cutlass._mlir.dialects.cute as _cute_ir
```
This `cutlass._mlir` module is built from CUTLASS source with MLIR support (using LLVM's MLIR infrastructure). It is NOT available in the standard `nvidia-cutlass` pip package. To use CuteDSL, one needs either:
1. A container image that includes pre-built CUTLASS MLIR bindings (e.g., FlashInfer nightly containers)
2. Building CUTLASS from source with MLIR support: `cmake -DCUTLASS_BUILD_MLIR=ON ...`

**NVFP4 + TRT-LLM Stability Issue**:
The NVFP4 model with `flashinfer_trtllm` runner on the standard path (`a2a=none`) crashes with CUDA errors during the first benchmark requests. This suggests either:
1. A bug in the TRT-LLM FP4 kernel when handling certain batch sizes
2. Memory corruption from incorrect FP4 weight handling in the disaggregated PD path
3. An incompatibility between the NVFP4 model checkpoint format and the TRT-LLM runner expectations

---

## Phase 4: Conclusions

### Key Findings

1. **CuteDSL + DeepEP LL is architecturally sound**: The code paths for combining CuteDSL with DeepEP (and by extension Mooncake/NIXL one-sided all2all) are clean and well-defined. The `DEEPEP_LL` dispatch format is the common interface.

2. **CuteDSL cannot run in our current container**: The `sglang-v0.5.9-cu129-arm64.sqsh` container lacks the CUTLASS MLIR Python bindings (`cutlass._mlir`) required by FlashInfer's CuteDSL backend. This is a build/packaging issue, not a code compatibility issue.

3. **FP8 baselines show TRT-LLM > DeepGEMM in our setup**:
   - FP8 TRT-LLM (no DeepEP): **8,784 tok/s**, TPOT 26.1ms
   - FP8 DeepGEMM + DeepEP LL: **7,647 tok/s**, TPOT 30.3ms
   - TRT-LLM without DeepEP outperforms DeepGEMM with DeepEP by ~15% on throughput and ~14% on TPOT

4. **NVFP4 serving is unstable in this container**: Both NVFP4 + TRT-LLM and NVFP4 + CuteDSL failed, though for different reasons (CUDA error vs missing dependency).

5. **One-sided all2all + CuteDSL is code-compatible**: Mooncake and NIXL dispatchers produce the exact same `DEEPEP_LL` format as DeepEP, making them plug-compatible with CuteDSL. No code changes are needed.

### Blocker: Container Requirement

To run CuteDSL benchmarks, we need a container that includes:
- FlashInfer built with CuteDSL MLIR support
- CUTLASS with MLIR Python bindings (`cutlass._mlir.dialects.cute`)

Options:
1. Use FlashInfer's official GB200 nightly container
2. Build a custom container with CUTLASS MLIR support
3. Use a container from the FlashInfer CI/CD pipeline that has CuteDSL support

### Recommendations

1. **Obtain a CuteDSL-ready container**: Before further benchmarking, secure a container with CUTLASS MLIR support. Contact the FlashInfer team or check their Docker Hub for GB200-compatible images.

2. **Once container is available, run the full benchmark matrix**: The YAML configs are ready at:
   - `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/nvfp4-cutedsl-deepep-cc256.yaml`
   - `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/nvfp4-cutedsl-deepep-sbo-cc256.yaml`

3. **Investigate NVFP4 + TRT-LLM stability**: The CUDA error with NVFP4 + TRT-LLM (job 2178802) should be reported as a potential bug.

4. **FP8 findings are useful**: The FP8 baselines (TRT-LLM 8,784 tok/s vs DeepGEMM+DeepEP 7,647 tok/s) provide a reference point. CuteDSL with SBO may close or exceed this gap for decode-heavy workloads once a proper container is available.

### File Inventory

- Report: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/report.md`
- Worktree: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/sglang/`
- Setup script: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/configs/setup-deepep-sglang-cutlass.sh`
- Fast setup script: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/configs/setup-cutedsl-fast.sh`
- Benchmark configs: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/*.yaml`
- FP8 benchmark results: `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2178804/logs/benchmark-rollup.json` (TRT-LLM) and `/home/lsam/lustre/projects/qwen3.5/srt-slurm/outputs/2178803/logs/benchmark-rollup.json` (DeepGEMM+DeepEP)

---

## Phase 5: CuteDSL Dependency Resolution & Incremental Testing (2026-04-05)

### Environment Verification (Phase 0) - PASSED

Confirmed inside container `sglang-v0.5.9-cu129-arm64.sqsh` on GB200:

| Component | Version | Location |
|-----------|---------|----------|
| sglang | 0.5.9 (editable) | `/sgl-workspace/sglang/python/sglang/` |
| flashinfer-python | 0.6.3 | `/usr/local/lib/python3.12/dist-packages` |
| flashinfer-cubin | 0.6.3 | `/usr/local/lib/python3.12/dist-packages` |
| nvidia-cutlass-dsl | 4.3.5 | `/usr/local/lib/python3.12/dist-packages` |
| CUDA | 12.9 | nvcc + torch.version.cuda |
| cuda-python | 13.2.0 | used by cutlass |

### Dependency Issues Found & Fixed

**Issue 1: `nvidia-cutlass` 3.8.0 shadows `nvidia-cutlass-dsl`**
- The container has OLD `nvidia-cutlass` 3.8.0 installed at `/root/.local/lib/python3.12/site-packages/cutlass/`
- This shadows the correct `nvidia-cutlass-dsl` 4.3.5 at `/usr/local/lib/python3.12/dist-packages/`
- The old package has a version comparison bug: compares CUDA 13.2.0 vs NVCC 12.9 element-wise (13>12 OK, but 2<9 FAIL)
- **Fix**: `pip uninstall nvidia-cutlass` + clean `/root/.local/lib/python3.12/site-packages/cutlass*`
- Applied in `setup-cutedsl-fast.sh`

**Issue 2: DeepEP `kNumMaxTopK=8` insufficient for Qwen3.5 (topk=10)**
- The container's pre-built DeepEP has `kNumMaxTopK=8` (for DeepSeek-V3/R1 with topk=8)
- Qwen3.5-397B-A17B uses `num_experts_per_tok=10`, exceeding this limit
- Runtime error: `RuntimeError: Failed: Assertion error internode_ll.cu:571 'num_topk <= kNumMaxTopK'`
- **Fix**: `rebuild-deepep.sh` patches source to `kNumMaxTopK=16` and recompiles
- Already in `setup-cutedsl-fast.sh` and `setup-deepep-sglang-cutlass.sh`

**Issue 3: CUDA graph capture fails with FP4 tensors**
- Error: `self.stride(-1) must be 1 to view Int as Float8_e4m3fn (different element sizes), but got 1024`
- Occurs during CUDA graph capture in decode server
- **Fix**: Add `disable-cuda-graph: true` to decode config
- Applied in `nvfp4-cutedsl-deepep-cc256.yaml`

### Import Verification - ALL PASSED

After applying fixes:
```
cutlass._mlir.dialects.cute: OK
flashinfer.cute_dsl (grouped_gemm_nt_masked): OK
deep_ep: OK
```

### Functional Test (Phase 1) - IN PROGRESS

**Approach**: Submitted batch jobs via srtctl with:
- `setup_script: setup-cutedsl-fast.sh` (DeepEP rebuild + cutlass fix only, ~3 min)
- `dynamo: version: "0.8.0"` (pip install, not source build, saving ~5 min)
- `disable-cuda-graph: true` on decode side

**Job History**:
| Job ID | Setup | Model Load | Inference | Issue |
|--------|-------|------------|-----------|-------|
| 2178953 | FAIL | - | - | `cutlass._mlir` missing (old setup script) |
| 2178993 | FAIL | - | - | Same as above |
| 2179899 | OK | Partial | - | Preempted during model loading (15 min setup) |
| 2180013 | Partial | - | - | Preempted during Rust compilation (dynamo source build) |
| 2180088 | OK | OK | FAIL | ZMQ port collision (node reuse) |
| 2180127 | OK | - | - | ZMQ port collision + preempted |
| 2180164 | OK | 27% | - | Preempted during model loading |

**Key Progress**:
- All three dependency issues (cutlass, DeepEP topk, CUDA graph) are resolved
- Setup completes successfully and CuteDSL server starts with correct config
- Model loads with `moe_runner_backend='flashinfer_cutedsl'` and `moe_a2a_backend='deepep'`
- Primary blocker is now cluster preemption (jobs killed within 5-15 min)

### Created Files

- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/configs/setup-cutedsl-fast.sh` - Fast setup (DeepEP + cutlass only)
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/phase1-test.sh` - Phase 0 env check
- `/home/lsam/lustre/projects/qwen3.5/srt-slurm/tasks/cutedsl-fp4-research/phase1-setup.sh` - Interactive setup

### Next Steps

1. Resubmit during lower-contention period to avoid preemption
2. Once job survives setup + loading (~8 min), functional test should proceed
3. If inference works, proceed to Phase 2 (benchmark)
