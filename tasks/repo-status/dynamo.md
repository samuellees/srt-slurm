# Dynamo 状态

**日期**: 2026-04-06

---

## 版本信息

Dynamo 没有独立的本地仓库。通过 srt-slurm recipe 中的 `dynamo.hash` 字段指定版本，由容器内的 sglang 自动拉取和构建。

| 项目 | 值 |
|------|------|
| **使用方式** | srt-slurm recipe yaml 中 `dynamo.hash` |
| **当前 hash** | `9ad38639ef380e7f147cfaac77a71c013224fb98` |
| **容器** | `sglang-v0.5.9-cu129-arm64.sqsh` |

---

## 使用场景

Dynamo 用于 Qwen3.5 PD 分离模式 (Prefill/Decode disaggregation)，作为服务编排层管理 prefill 和 decode worker。

### 当前 recipe 配置 (srt-slurm `recipes/qwen3.5/dynamo/`)

共 27 个 yaml 配置文件，覆盖两组 topology × 多个 concurrency:

**Group 1: DEP4-DEP4** (Prefill/Decode 均使用 DP4+TP4+EP4)
- `1p1d-dep4-dep4-dg-dpep-cc{4,8,16,32,64,128,256,512,1024}.yaml` — deep_gemm + deepep MoE
- `1p1d-dep4-dep4-tllmg-nodpep-cc{4,8,16,32,64,128,256,512,1024}.yaml` — trtllm_gen MoE (无 deepep)

**Group 2: TP4-DEP4** (Prefill: TP4, Decode: DP4+TP4+EP4)
- `1p1d-tp4-dep4-dg-dpep-cc{4,8,16,32,64,128,256,512,1024}.yaml` — deep_gemm + deepep MoE

### 其他 Dynamo recipe 目录

- `recipes/qwen3.5/dynamo-acc/` — Dynamo 精度测试配置
- `recipes/qwen3.5/dynamo-acc-nvfp4/` — Dynamo NV-FP4 精度测试
- `recipes/qwen3.5/dynamo-nsys/` — Dynamo nsys profiling 配置

---

## 关键配置参数

所有 Dynamo recipe 使用 Mooncake 作为 KV transfer backend（通过 `SGLANG_DISAGG_STAGING_BUFFER=true` 启用）:

```yaml
dynamo:
  hash: "9ad38639ef380e7f147cfaac77a71c013224fb98"

backend:
  prefill_environment:
    SGLANG_MOONCAKE_CUSTOM_MEM_POOL: "True"
    SGLANG_DISAGG_STAGING_BUFFER: "true"  # 启用 Mooncake staging buffer
  decode_environment:
    SGLANG_MOONCAKE_CUSTOM_MEM_POOL: "True"
    SGLANG_DISAGG_STAGING_BUFFER: "true"
```

---

## 已删除的旧配置

`recipes/qwen3.5/nixl/` 目录下 7 个 yaml 已被删除（工作区中标记为 deleted）：
- `1p1d-dep4-dep4.yaml`, `1p1d-tep4-tep4.yaml`, `1p1d-tp4-tp4.yaml`, `1p1d-tp4-tp4-mtp.yaml`
- `agg-dep4.yaml`, `agg-tep4.yaml`, `agg-tp4.yaml`

这些是早期 NIXL transfer backend 的配置，已被 Dynamo + Mooncake 方案取代。
