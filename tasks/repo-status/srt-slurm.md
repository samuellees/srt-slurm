# srt-slurm 代码仓库状态

**日期**: 2026-04-06
**路径**: `/home/lsam/lustre/projects/qwen3.5/srt-slurm`

---

## 版本信息

| 项目 | 值 |
|------|------|
| **分支** | `main` |
| **最新 commit** | `f0a303b` — Avoid writing resolved override configs next to source (#233) |
| **本地分支** | `main` (当前), `feat/configurable-warmup-mult`, `fix-deepep-nvshmem-discovery`, `fix-uv-path-race` |

---

## 已修改文件 (tracked, +21/-664)

### 1. `configs/rebuild-deepep.sh` (+1/-1)

NVSHMEM 查找路径排除 flashinfer 目录：
```bash
# before
find /usr/local -name "nvshmem" -type d 2>/dev/null | head -1
# after
find /usr/local -name "nvshmem" -type d -not -path "*/flashinfer*" 2>/dev/null | head -1
```

### 2. `recipes/qwen3.5/nixl/*.yaml` (7 files deleted, -664 lines)

删除了所有 NIXL transfer backend 的 Qwen3.5 配置，已被 `recipes/qwen3.5/dynamo/` 取代:
- `1p1d-dep4-dep4.yaml`, `1p1d-tep4-tep4.yaml`, `1p1d-tp4-tp4.yaml`, `1p1d-tp4-tp4-mtp.yaml`
- `agg-dep4.yaml`, `agg-tep4.yaml`, `agg-tp4.yaml`

### 3. `src/srtctl/benchmarks/sa_bench.py` (+2)

传递 `num_prompts_mult` 和 `num_warmup_mult` 参数到 bench.sh。

### 4. `src/srtctl/benchmarks/scripts/sa-bench/bench.sh` (+6/-2)

- 新增 `NUM_PROMPTS_MULT` (第 13 参数, 默认 10) 和 `NUM_WARMUP_MULT` (第 14 参数, 默认 2)。
- `num_warmup_prompts = concurrency * NUM_WARMUP_MULT`
- `num_prompts = concurrency * NUM_PROMPTS_MULT`

### 5. `src/srtctl/core/schema.py` (+2)

`BenchmarkConfig` 新增字段:
- `num_prompts_mult: int | None` — 总请求数倍数
- `num_warmup_mult: int | None` — warmup 请求数倍数

### 6. `src/srtctl/frontends/sglang.py` (+9)

- 新增 `_build_preamble()` 方法，为 sglang-router 前端进程添加 bash preamble（自动安装 `sglang-router` pip 包）。
- Router 进程跳过完整的 `setup_script`（DeepEP 编译等），只需 `sglang-router` 包即可。

### 7. `src/srtctl/templates/job_script_minimal.j2` (+2/-2)

将 `PATH="$HOME/.local/bin:$PATH"` 提前到 uv 安装检查之前，确保即使 uv 已安装但不在 PATH 中也能找到。

---

## 新增文件 (untracked)

### 配置脚本 (`configs/`)

| 文件 | 用途 |
|------|------|
| `rebuild-deepep-topk11.sh` | DeepEP kNumMaxTopK=11 重编译 |
| `rebuild-deepep-topk16.sh` | DeepEP kNumMaxTopK=16 重编译 |
| `reinstall-sglang-from-source.sh` | 源码安装 SGLang |
| `setup-deepep-and-sglang.sh` | DeepEP + SGLang 联合安装 |
| `setup-deepep-topk11-and-sglang.sh` | topk11 DeepEP + SGLang |
| `setup-deepep-topk16-and-sglang.sh` | topk16 DeepEP + SGLang |
| `setup-deepep-sglang-cutlass.sh` | DeepEP + SGLang + CUTLASS |
| `setup-deepep-sglang-polling-fix.sh` | DeepEP + SGLang + polling fix |
| `setup-cutedsl-*.sh` (4 files) | CuteDSL 各种安装模式 |
| `deepgemm-cache/` | 预编译 DeepGemm kernel cache |

### Recipe 目录 (untracked)

| 目录 | 用途 |
|------|------|
| `recipes/qwen3.5/dynamo/` | Dynamo PD 分离性能测试 (27 configs) |
| `recipes/qwen3.5/dynamo-acc/` | Dynamo 精度测试 |
| `recipes/qwen3.5/dynamo-acc-nvfp4/` | NV-FP4 精度测试 |
| `recipes/qwen3.5/dynamo-nsys/` | nsys profiling |
| `recipes/qwen3.5/sgl-router/` | SGLang router 模式 |

### 任务目录 (`tasks/`)

| 目录 | 用途 |
|------|------|
| `tasks/deepep-topk10/` | DeepEP topk10 PR #20413 测试数据和报告 |
| `tasks/kv-transfer-speed/` | KV transfer 延迟优化实验 |
| `tasks/kv-transfer-fix/` | KV transfer fix |
| `tasks/cc32-deadlock/` | cc32 死锁调查 |
| `tasks/cutedsl-fp4-research/` | CuteDSL FP4 研究 |
| `tasks/repo-status/` | 本文件所在目录 |

### 其他

- `pr-docs/` — PR 文档

---

## 本地分支

| 分支 | 状态 |
|------|------|
| `feat/configurable-warmup-mult` | sa-bench warmup/prompts 倍数可配置化 |
| `fix-deepep-nvshmem-discovery` | DeepEP NVSHMEM 路径查找修复 |
| `fix-uv-path-race` | uv PATH 竞态条件修复 |
