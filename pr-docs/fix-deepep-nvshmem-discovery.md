# PR: fix DeepEP nvshmem discovery and error handling in setup scripts

## Branch
- **Source**: `fix-deepep-nvshmem-discovery` on `samuellees/srt-slurm`
- **Target**: `main` on `ishandhanani/srt-slurm`

## Title
fix: exclude flashinfer's incomplete nvshmem from DeepEP build and fail fast on missing nvshmem

## Description

### Problem
DeepEP build fails with `nvshmem.h: No such file or directory` on OCI nodes that lack a standalone nvshmem installation. Two issues compound:

1. **Wrong nvshmem discovered**: `rebuild-deepep.sh` uses `find /usr/local -name nvshmem -type d` to locate nvshmem, but this picks up flashinfer's **incomplete** bundled copy at `/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/nvshmem/`. This directory has `lib/` (shared objects) but **no `include/nvshmem.h`**, so DeepEP compilation fails:
   ```
   /sgl-workspace/DeepEP/csrc/kernels/configs.cuh:62:10: fatal error: nvshmem.h: No such file or directory
      62 | #include <nvshmem.h>
   ```

2. **Error silently swallowed**: `setup-deepep-and-sglang.sh` catches the build failure with `|| echo "WARNING: ..."`, so the job continues without DeepEP. When sglang later tries to use deepep at runtime, it crashes with a less obvious error.

### Fix

**`configs/rebuild-deepep.sh`** — exclude flashinfer's incomplete nvshmem from discovery:

```diff
-NVSHMEM_DIR=$(find /usr/local -name "nvshmem" -type d | head -1)
+NVSHMEM_DIR=$(find /usr/local -name "nvshmem" -type d -not -path "*/flashinfer*" 2>/dev/null | head -1)
```

**`configs/setup-deepep-and-sglang.sh`** — fail fast instead of swallowing the error:

```diff
-bash /configs/rebuild-deepep.sh || echo "WARNING: DeepEP rebuild failed (non-fatal for router processes)"
+bash /configs/rebuild-deepep.sh
```

With `set -eux` already at the top of the wrapper script, a DeepEP build failure now exits the entire setup immediately, so jobs fail early with a clear error instead of crashing mid-inference.

### Impact
- **Before**: Jobs using deepep silently skip DeepEP build, then crash at runtime with unclear errors; or build against flashinfer's incomplete nvshmem and fail with missing header
- **After**: On nodes with real nvshmem, DeepEP builds correctly (flashinfer path excluded). On nodes without nvshmem, job fails immediately at setup with clear "NVSHMEM installation not found" message

### Files Changed
- `configs/rebuild-deepep.sh` — add `-not -path "*/flashinfer*"` to nvshmem discovery (+1, -1)
- `configs/setup-deepep-and-sglang.sh` — remove error swallowing on DeepEP build failure (+1, -1)

### Root Cause Analysis
The `flashinfer-jit-cache` pip package bundles a partial nvshmem installation at:
```
/usr/local/lib/python3.12/dist-packages/flashinfer_jit_cache/jit_cache/nvshmem/
├── lib/
│   ├── libnvshmem_host.so.3
│   └── libnvshmem_device.a
└── (no include/ directory — missing nvshmem.h)
```

This is sufficient for flashinfer's own JIT-compiled kernels (which only need to link against nvshmem), but **not** for compiling DeepEP from source (which needs the C headers).

### Affected Jobs
Example failure: Job 2169304 (`dg-dpep-cc4`) on node `nvl72161-T06`
- 4 out of 9 dg-dpep performance sweep jobs failed due to this issue
- Jobs allocated to nodes with standalone nvshmem succeeded normally

### Tested
- After fix: DeepEP build correctly finds standalone nvshmem on nodes that have it
- After fix: Jobs fail immediately with clear error on nodes missing nvshmem (no silent fallthrough)
