# DSV3 Accuracy Results -- DeepEP topk10 Patch

Date: 2026-04-05

## Test Configuration

- Model: DeepSeek-V3-0324 (FP8)
- Benchmark: GPQA (198 examples, 8 repeats, 128 threads, max_tokens=65536)
- Setup: 2 nodes, 4 GPUs/node, aggregated mode, DeepEP low_latency
- Tuned params: max-running-requests=128, mem-fraction-static=0.78, cuda-graph-max-bs=128

## Results

| Config | kNumMaxTopK | Job ID | GPQA Mean | Scores |
|--------|-------------|--------|-----------|--------|
| before (baseline) | 9 | 2186261 | **0.605** | [0.571, 0.571, 0.581, 0.596, 0.616, 0.646, 0.611, 0.646] |
| after-11 | 11 | 2185914 | **0.595** | [0.616, 0.566, 0.591, 0.611, 0.606, 0.596, 0.576, 0.601] |
| after-16 | 16 | 2185915 | **0.595** | [0.601, 0.581, 0.591, 0.596, 0.611, 0.606, 0.611, 0.566] |

## Analysis

- All three configurations produce very similar GPQA scores (~0.595-0.605).
- The difference between baseline (0.605) and the patched versions (0.595) is within the standard deviation of the repeated measurements.
- Both kNumMaxTopK=11 and kNumMaxTopK=16 produce identical mean scores (0.595).
- Conclusion: The DeepEP topk10 patch (increasing kNumMaxTopK from 9 to 11 or 16) does not degrade accuracy for DSV3 (topk=8).

## Notes

- Original job 2185912 (before) failed due to ZMQ port conflict (`Address already in use: tcp://10.109.20.130:29503`) because it was co-located on the same rack (nvl72132) as job 2185914. Resubmitted as 2186261 on a different rack (nvl72150).
- The last repeat in each benchmark run was significantly slower (~25-27 min vs ~8 min for other repeats), likely due to long-running requests with max_tokens=65536.

## Log Locations

- before: `/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/lsam/projects/qwen3.5/srt-slurm/outputs/2186261/logs/`
- after-11: `/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/lsam/projects/qwen3.5/srt-slurm/outputs/2185914/logs/`
- after-16: `/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/lsam/projects/qwen3.5/srt-slurm/outputs/2185915/logs/`
