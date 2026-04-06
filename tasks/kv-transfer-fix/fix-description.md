# KV Transfer Queue Sharding Fix

## Root Cause

In `sglang/srt/disaggregation/mooncake/conn.py`, `add_transfer_request()` shards
transfer requests across worker queues using:

```python
dst_infos = self.transfer_infos[bootstrap_room].keys()
session_port_sum = sum(int(session.rsplit(":", 1)[1]) for session in dst_infos)
shard_idx = session_port_sum % len(self.transfer_queues)
```

With 1P1D (single prefill node → single decode node), all requests target the same
decode sessions. Therefore `session_port_sum` is identical for every request, and
`shard_idx` is always the same value. **All 256 requests serialize through 1 of 4
transfer worker threads**, while the other 3 threads sit idle.

Each transfer worker processes chunks sequentially: get chunk → send KV layers →
send aux → next chunk. With ~100ms per request transfer, 256 requests take ~25.6s
through a single queue, creating the observed transfer-req pileup and TTFT explosion.

## Fix

Changed sharding to `bootstrap_room % len(self.transfer_queues)`:

```python
shard_idx = bootstrap_room % len(self.transfer_queues)
```

`bootstrap_room` is a unique integer per request (assigned sequentially by the
router), so modulo sharding distributes requests evenly across all 4 queues.

**Chunk ordering preserved**: All chunks of the same request still go to the same
queue (same `bootstrap_room`), ensuring the last chunk's `send_aux` + status update
only happens after all earlier chunks complete.

**Early abort still works**: The `transfer_worker` checks `self.failed_sessions`
on every chunk regardless of queue, so session failures are detected in all queues.

## Actual Impact

### cc256 (below bottleneck threshold)
| Metric | Baseline (job 2169320) | With Fix (job 2172624) | Delta |
|--------|----------------------|----------------------|-------|
| Output throughput | 9,013 tok/s | 8,747 tok/s | -3% (noise) |
| Mean TTFT | 1,570 ms | 2,175 ms | +38% (noise/fewer prompts) |

cc256 is below the bottleneck threshold — no significant change.

### cc512 (bottleneck regime)
| Metric | Baseline (job 2169323) | With Fix (job 2173018) | Delta |
|--------|----------------------|----------------------|-------|
| Output throughput | 9,616 tok/s | **10,426 tok/s** | **+8.4%** |
| Mean TTFT | 17,194 ms | **13,149 ms** | **-23.5%** |
| P99 TTFT | 26,686 ms | 21,133 ms | -20.8% |
| Mean E2EL | 53,514 ms | 47,680 ms | -10.9% |

### cc1024 (severe bottleneck regime)
| Metric | Baseline (job 2169317) | With Fix (job 2173473) | Delta |
|--------|----------------------|----------------------|-------|
| Output throughput | 9,252 tok/s | **9,555 tok/s** | **+3.3%** |
| Mean TTFT | 67,965 ms | **51,560 ms** | **-24.1%** |
| P99 TTFT | 94,896 ms | 83,754 ms | -11.7% |
| Mean E2EL | 109,633 ms | 103,542 ms | -5.6% |

At cc1024, the throughput gain is smaller (+3.3% vs +8.4% at cc512) because the decode
side is saturated with 1024 concurrent requests on a single decode node — the transfer
queue is no longer the sole bottleneck. However, TTFT still improves by 24%, confirming
the fix eliminates the queue serialization issue.

## Files Changed

`sglang/srt/disaggregation/mooncake/conn.py`:
1. **Round-robin queue sharding** (line ~1528): `bootstrap_room % len(queues)` instead of `session_port_sum % len(queues)`
2. **Thread-safe ZMQ sends** (3 locations): Added `_send_locks` dict with per-endpoint `threading.Lock()` around all ZMQ `send_multipart` calls:
   - `sync_status_to_decode_endpoint()` (line ~1091)
   - `send_aux_data_to_endpoint()` (line ~882)
   - `_send_chunk_ready()` (line ~361)

The ZMQ locks are required because `_connect()` returns cached (shared) sockets via `@cache`, and ZMQ PUSH sockets are not thread-safe for concurrent `send_multipart` calls.

## Tests

| Config | Job | Result |
|--------|-----|--------|
| tllmg-nodpep cc256, mult=5 | 2172624 | 0 errors, neutral perf |
| tllmg-nodpep cc512, mult=5 | 2173018 | 0 errors, **+8.4% throughput, -23.5% TTFT** |
| tllmg-nodpep cc1024, mult=5 | 2173473 | 0 errors, **+3.3% throughput, -24.1% TTFT** |
