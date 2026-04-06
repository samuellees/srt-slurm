# KV Cache Transfer Bottleneck in PD Disaggregated Mode

**Issue**: https://github.com/sgl-project/sglang/issues/22095
**Our comment**: https://github.com/sgl-project/sglang/issues/22095#issuecomment-4186557253
**Date**: 2026-04-04
**Status**: Investigating

## Problem Summary

In prefill-decode disaggregated serving, KV cache transfer between prefill and decode nodes becomes the bottleneck at high concurrency, causing:
- Prefill side: elevated `#inflight-req` (requests completed prefill but waiting for KV transfer to finish)
- Decode side: large `#transfer-req` queue (requests whose KV cache is still being transferred), while `#running-req` stays low
- Output throughput plateaus and then drops at high concurrency
- TTFT explodes (67s at cc1024 vs 1.5s at cc256)

## Our Environment

- **Model**: Qwen3.5-397B-A17B-FP8
- **Config**: 1P1D, P=DEP4, D=DEP4 (DeepEP low_latency)
- **Hardware**: GB200 NVL, 4 GPUs/node, 1 prefill node + 1 decode node
- **SGLang**: v0.5.9 container + staging buffer patches
- **Transfer backend**: Mooncake (staging buffer enabled)
- **Workload**: ISL=1024, OSL=1024, sa-bench

## Our Data

### Benchmark Results (dg-dpep sweep, 2026-04-04)

| Concurrency | Output Throughput | Mean TTFT | Mean E2EL | Max #transfer-req | Notes |
|------------|------------------|-----------|-----------|-------------------|-------|
| 4 | 218.9 tok/s | 372 ms | 18,657 ms | low | Normal |
| 8 | 417.0 tok/s | 504 ms | 19,551 ms | low | Normal |
| 64 | 2,536.6 tok/s | 994 ms | 25,576 ms | low | Normal |
| 128 | 4,556.5 tok/s | 1,159 ms | 28,373 ms | low | Normal |
| 256 | 7,869.4 tok/s | 1,522 ms | 32,768 ms | 63 | Transfer queue building up |
| 512 | 9,965.1 tok/s | 12,647 ms | 50,829 ms | 127 | **TTFT 8x jump**, transfer bottleneck |
| 1024 | 8,830.8 tok/s | 67,023 ms | 114,912 ms | 252 | **Throughput drops**, severe bottleneck |

### Key Observations

1. **Throughput peaks at cc512 (~10k tok/s) then drops at cc1024 (~8.8k tok/s)** — classic backpressure from KV transfer bottleneck.

2. **#transfer-req scales ~linearly with concurrency**: cc256→63, cc512→127, cc1024→252. This means the transfer pipeline can only drain ~10 req/s regardless of how many are queued.

3. **Decode #running-req stays low despite high transfer queue**: at cc1024, decode typically runs 40-84 requests per DP shard while 225+ requests are stuck in transfer. The decode engine is starved.

4. **Prefill is NOT the bottleneck**: prefill #inflight-req peaks at ~26, and prefill throughput (2k-6k tok/s per batch) is much higher than the effective drain rate. Prefill batches are small (1-4 seqs) because the bottleneck is downstream.

5. **TTFT explosion**: 372ms (cc4) → 1,522ms (cc256) → 67,023ms (cc1024). The 44x TTFT increase from cc256 to cc1024 is entirely due to queueing in the transfer pipeline.

### Decode Log Evidence (cc1024, Job 2169299)

Steady state around 10:45:16:
```
#running-req: 1, #transfer-req: 62, gen throughput: 59.3 tok/s   (DP shard, early ramp)
#running-req: 1, #transfer-req: 91, gen throughput: 56.3 tok/s   (still ramping)
#running-req: 1, #transfer-req: 252, gen throughput: ~57 tok/s   (saturated)
```

Note: `#running-req: 1` per log line is per-DP-shard. With DP=4, total running ≈ 40-84 across shards. But 252 transfer-req means 252 requests are blocked waiting for KV data.

### Prefill Log Evidence (cc1024, Job 2169299)

```
#inflight-req: 26 (peak), typically 1-5
#queue-req: 0 (prefill is never queued — transfer is the gate)
input throughput: 2k-170k tok/s (bursty, depends on batch size)
```

## Comparison with Issue #22095 (DeepSeek-R1 FP4, 48 GPUs)

| Metric | Their Report (DSR1, 48 GPU) | Our Data (Qwen3.5, 8 GPU) |
|--------|----------------------------|---------------------------|
| Transfer-req peak | 155-188 | 252 |
| Prefill inflight | 17-29 | 1-26 |
| Decode running | 68-101/shard | 40-84 total |
| Gen throughput/shard | 2,020-2,788 tok/s | 2,258 tok/s avg |
| TTFT at high cc | 10,215 ms (cc2048) | 67,023 ms (cc1024) |

The symptoms are identical: KV transfer becomes a fixed-rate bottleneck, and everything backs up behind it.

## Root Cause Hypotheses

### H1: Mooncake transfer serialization
Mooncake KV transfer may be serializing requests rather than pipelining them. If each transfer takes ~100ms for 1024 tokens of KV cache, and transfers happen one-at-a-time, max throughput = ~10 req/s — matching our observations.

### H2: Staging buffer contention
With `SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=512` and `SGLANG_DISAGG_STAGING_POOL_SIZE_MB=4096`, the staging buffer may be undersized for high concurrency, causing transfers to wait for buffer space.

### H3: Decode-side transfer completion polling
The decode scheduler may not be efficiently polling for transfer completions, adding latency between transfer finish and request becoming runnable.

### H4: Regression in transfer orchestration (v0.5.8 → v0.5.9)
Issue #22095 bisected the regression to between v0.5.8 and v0.5.9. The transport layer (Mooncake/NIXL) is ruled out since both backends show the same degradation — the bottleneck is in the higher-level disaggregation orchestration code.

## Investigation Plan

### Phase 1: Identify the serialization point
1. **Profile KV transfer timing**: Add timestamps around `transfer_kv_cache` calls in the disaggregation code to measure per-request transfer latency vs time-between-transfers
2. **Check transfer concurrency**: Determine if mooncake/staging buffer allows concurrent transfers or serializes them
3. **Examine decode scheduler transfer polling**: Check `PrefillAddrSender` / `DecodeAddrReceiver` for serialization

### Phase 2: Locate the regression
1. **Test with SGLang v0.5.8**: Run same benchmark to establish baseline (requires finding compatible container)
2. **Bisect commits**: Focus on `sglang/srt/disaggregation/` changes between v0.5.8 and v0.5.9

### Phase 3: Fix or workaround
1. **Increase transfer parallelism**: If transfers are serialized, allow N concurrent transfers
2. **Tune staging buffer**: Test with larger `STAGING_BUFFER_SIZE_MB` and `STAGING_POOL_SIZE_MB`
3. **Reduce KV size**: Test with smaller page_size or KV compression

## Key Source Files

SGLang disaggregation code (to investigate):
- `sglang/srt/disaggregation/mooncake/` — Mooncake transfer backend
- `sglang/srt/disaggregation/decode.py` — Decode-side transfer orchestration
- `sglang/srt/disaggregation/prefill.py` — Prefill-side transfer orchestration
- `sglang/srt/managers/scheduler.py` — Scheduler interaction with transfer queue

## Related Jobs

| Job ID | Config | Status | Notes |
|--------|--------|--------|-------|
| 2169299 | cc1024, dg-dpep | Pass | transfer-req peaks at 252, throughput 8.8k |
| 2169302 | cc256, dg-dpep | Pass | transfer-req peaks at 63, throughput 7.9k |
| 2169897 | cc512, dg-dpep | Pass | transfer-req peaks at 127, throughput 10k |
| 2169300 | cc128, dg-dpep | Pass | transfer-req low, throughput 4.6k |
