# PR: make sa-bench warmup and num_prompts multipliers configurable

## Branch
- **Source**: `feat/configurable-warmup-mult` on `samuellees/srt-slurm`
- **Target**: `main` on `ishandhanani/srt-slurm`

## Title
feat: make sa-bench warmup and num_prompts multipliers configurable

## Description

### Problem
`bench.sh` hardcodes two key multipliers that control how many prompts are sent during warmup and benchmark phases:

```bash
num_warmup_prompts=$((concurrency * 2))   # line 107
num_prompts=$((concurrency * 10))          # line 124
```

These values are not always appropriate:
- **Warmup (`*2`)**: For profiling (nsys) runs, we want minimal warmup (`*1`) to reduce time before the actual capture window. For high-concurrency configs (cc=1024), `*2` means 2048 warmup prompts which is excessive.
- **Benchmark (`*10`)**: For quick validation sweeps, `*10` at high concurrency (e.g., cc=1024 → 10240 prompts) takes too long. Some configs already need `*1` or `*5`.

Neither multiplier was exposed to the YAML config layer, so changing them required editing `bench.sh` directly.

### Fix

Add two new optional fields to `BenchmarkConfig`:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_prompts_mult` | `int` | `10` | Benchmark prompts = `concurrency * num_prompts_mult` |
| `num_warmup_mult` | `int` | `2` | Warmup prompts = `concurrency * num_warmup_mult` |

The values flow through three layers:

1. **`schema.py`** — new fields on `BenchmarkConfig`
2. **`sa_bench.py`** — passes them as positional args 13 and 14 to `bench.sh`
3. **`bench.sh`** — reads `${13:-10}` and `${14:-2}`, replaces hardcoded `* 10` and `* 2`

Defaults match the previous hardcoded values, so existing configs without these fields behave identically.

### Usage

```yaml
benchmark:
  type: sa-bench
  isl: 1024
  osl: 1024
  concurrencies: "128"
  num_prompts_mult: 1    # benchmark: 128 prompts (was 1280)
  num_warmup_mult: 1     # warmup: 128 prompts (was 256)
```

### Files Changed
- `src/srtctl/core/schema.py` — add `num_prompts_mult` and `num_warmup_mult` fields to `BenchmarkConfig` (+2)
- `src/srtctl/benchmarks/sa_bench.py` — pass new fields as positional args 13/14 to bench.sh (+2)
- `src/srtctl/benchmarks/scripts/sa-bench/bench.sh` — accept `NUM_PROMPTS_MULT` and `NUM_WARMUP_MULT` params, use them in place of hardcoded `10` and `2` (+4, -2)

### Tested
- Without config fields: defaults to `*10` / `*2` (backward compatible)
- With `num_prompts_mult: 1` and `num_warmup_mult: 1`: confirmed reduced prompt counts in sa-bench output
