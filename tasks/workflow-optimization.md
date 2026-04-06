# SRT-SLURM Benchmark Workflow Optimization Opportunities

**Date**: 2026-04-04
**Scope**: Research only — no code changes

## Executive Summary

The srt-slurm framework has optimization opportunities in three main areas:
1. **Redundant setup on every job** (~15-30s per worker per job)
2. **Dynamo git clone + compile from source** (~120-180s per worker per job)
3. **Health check polling interval** (~10-30s unnecessary wait)

Total estimated savings: **2-4 minutes per job**, compounding across multi-job sweeps.

---

## 1. Setup Script Overhead

### Current Behavior

Every job runs `setup-deepep-and-sglang.sh` on each worker, which:

1. **`rebuild-deepep.sh`**: Applies `sed` patch (`kNumMaxTopK=16`) to DeepEP source, then `pip install -e . --no-build-isolation`
2. **`reinstall-sglang-from-source.sh`**: Uninstalls all flashinfer packages, re-installs sglang from lustre source, then re-installs `flashinfer-jit-cache==0.6.6` from custom index

### Why It's Suboptimal

- **DeepEP patch is static**: The sed command modifying `kNumMaxTopK` runs every job, but the source never changes. Could be baked into the source checkout once.
- **flashinfer reinstall is redundant**: Uninstalls + reinstalls the same flashinfer 0.6.6 every time. The version is pinned and rarely changes.
- **Network overhead**: Downloads flashinfer wheels from `flashinfer.ai/whl/cu129` on every job.

### Recommended Fix

- Add version check before flashinfer reinstall: `pip show flashinfer-python 2>/dev/null | grep -q "0.6.6" && echo "skip"`.
- Apply the DeepEP patch at source-checkout time (once), not at runtime.
- Use `pip install -e python --no-build-isolation --no-deps` when deps haven't changed.

**Estimated savings**: 15-30 seconds per worker per job.

---

## 2. Dynamo Installation

### Current Behavior

When `dynamo.hash` is specified in config, every worker runs:
1. `git clone https://github.com/ai-dynamo/dynamo.git`
2. `git checkout <hash>`
3. Build Rust bindings: `maturin build` (compiles Rust code)
4. `pip install ai_dynamo_runtime*.whl`
5. `pip install -e .`

This happens on **every worker** (prefill, decode, frontend) independently.

### Why It's Suboptimal

- **Rust compilation takes 60-120 seconds** per worker. With 3 workers, that's 3-6 minutes of total compile time.
- **Git clone from GitHub** adds network latency and potential flakiness.
- **Same binary on every worker**: All workers build the exact same wheel for the same commit hash.

### Recommended Fix

- **Pre-build dynamo wheel once** (on the head node or at image build time) and distribute the wheel to workers.
- **Cache the wheel on lustre** keyed by commit hash: `/lustre/.../dynamo-wheels/<hash>/ai_dynamo_runtime*.whl`. If cached, skip clone + build entirely.
- **Share git clone**: Clone once to a shared lustre path, have workers install from there.

**Estimated savings**: 60-120 seconds per job (most impactful optimization).

---

## 3. Health Check Polling

### Current Behavior

`orchestrator.py` polls `http://<head>:8000/health` every **10 seconds** waiting for all workers to report healthy. With 2 workers (1P + 1D), this means up to 10 seconds wasted if the last worker becomes healthy right after a poll.

### Recommended Fix

- Reduce polling interval to 2-3 seconds (health endpoint is lightweight).
- Add exponential backoff: start at 1s, double up to 10s max.

**Estimated savings**: 5-10 seconds per job.

---

## 4. Benchmark Script Dependencies

### Current Behavior

`bench.sh` runs `ensure_sa_bench_deps()` which checks if Python packages (`aiohttp`, `numpy`, `pandas`, etc.) are importable. If not, creates a venv and installs them.

### Status

This is already optimized — the check is fast (single Python import test) and skips venv creation when deps are present. The container typically has all deps.

### Minor Improvement

The `ensure_sa_bench_deps` function creates `/tmp/sa-bench-venv` with `--system-site-packages`. If deps ARE missing, the pip install takes 10-20 seconds. This could be pre-installed in the container.

---

## 5. Benchmark Warmup

### Current Behavior

Warmup sends `concurrency * NUM_WARMUP_MULT` prompts at `request_rate=250`. Default `NUM_WARMUP_MULT=2`.

For cc=256 with mult=2: 512 warmup prompts at ISL=1024, OSL=1024. At rate=250, sending takes ~2s, but waiting for all prompts to complete takes much longer (~60-120s at high OSL).

### Recommendation

- For profiling/quick-validation runs, `NUM_WARMUP_MULT=1` is sufficient (already configurable via our PR).
- Consider a "warmup until steady-state" mode that monitors throughput stability rather than a fixed count.

---

## 6. Worker Log Flushing

### Current Behavior

Worker logs use `--output` flag with srun, writing to files on lustre. Log lines may be buffered.

### Note

`PYTHONUNBUFFERED=1` is set in all environments, which handles Python stdout buffering. This is already optimized.

---

## Priority Summary

| Optimization | Estimated Savings | Difficulty | Impact |
|-------------|------------------|-----------|--------|
| Cache dynamo wheel by hash | 60-120s/job | Medium | High |
| Skip redundant flashinfer reinstall | 15-30s/worker | Easy | Medium |
| Bake DeepEP patch into source | 5-10s/worker | Easy | Low |
| Faster health check polling | 5-10s/job | Easy | Low |
| Pre-install bench deps in container | 0-20s/job | Easy | Low |

**Total potential savings**: ~2-4 minutes per job, especially from dynamo caching.
