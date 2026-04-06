# CuteDSL FP4 MoE Shape Mismatch Bug Analysis

## Bug Summary

When using `flashinfer_cutedsl` MoE runner backend with DeepEP NVFP4 dispatch (`SGLANG_MOE_NVFP4_DISPATCH=1`), the assertion in `flashinfer_cutedsl_moe.py:108` fails:

```
AssertionError: w1 last dim * 2 must equal k, got 2048 vs k=2048
```

This error message is misleading: `w1.shape[-1]=2048` and `k=2048` look equal, but the assertion checks `w1.shape[-1] * 2 == k`, i.e. `4096 == 2048`, which fails.

## Root Cause

**Layout mismatch between DeepEP NVFP4 dispatch output and flashinfer CuteDSL's expected input format.**

### The Two Paths

The CuteDSL kernel function `flashinfer_cutedsl_moe_masked` handles two cases:

1. **Non-quantized path** (bf16 dispatch, `hidden_states[1] is None`):
   - Input: `[num_experts, m, k]` bf16
   - Calls `scaled_fp4_grouped_quantize` which returns `a_q` in **transposed logical layout** `[m, k//2, num_experts]` (via `permute(1,2,0)`)
   - Line 88 unpacks correctly: `m, k_by_2, num_experts = a_q.shape`

2. **Pre-quantized path** (NVFP4 dispatch, `hidden_states[1] is not None`):
   - Input from DeepEP: `[num_experts, m, hidden//4]` as uint32
   - `.view(torch.uint8)` expands to `[num_experts, m, hidden]` as uint8
   - Line 88 unpacks as `m, k_by_2, num_experts = a_q.shape`
   - Gets: `m=num_experts, k_by_2=m, num_experts=hidden` -- **ALL WRONG**

### Data Flow

```
DeepEP low_latency_dispatch(use_nvfp4=True)
  -> packed_recv_x: [E, M, hidden//4] uint32
  -> packed_recv_x_scales: [32, 4, M//128, 4, hidden//64, E] uint8

dispatch_b (deepep.py:588)
  -> hidden_states = packed_recv_x   (not the tuple)
  -> hidden_states_scale = packed_recv_x_scales

forward_flashinfer_cutedsl (ep_moe/layer.py:322)
  -> x = (hidden_states, hidden_states_scale)
  -> calls apply_without_routing_weights

modelopt_quant.py:2047
  -> flashinfer_cutedsl_moe_masked(hidden_states=x, ...)

flashinfer_cutedsl_moe.py:86-89
  -> a_q = x[0].view(torch.uint8)       # [E, M, hidden] uint8
  -> m, k_by_2, num_experts = a_q.shape  # m=E, k_by_2=M, num_experts=hidden  <- BUG
  -> k = k_by_2 * 2                      # k = 2*M (wrong, should be hidden)
```

### Why the Non-Quantized Path Works

`scaled_fp4_grouped_quantize` (flashinfer/quantization/fp4_quantization.py:530-545):
- Allocates output as `[l, m, k//2]` uint8
- Returns `output.permute(1, 2, 0)` -> logical shape `[m, k//2, l]`
- This matches the CuteDSL kernel's expected `[m, k//2, num_experts]` layout

## Bug Attribution

**This is a bug in flashinfer's `flashinfer_cutedsl_moe.py`** (the pre-quantized input handling at lines 84-89).

The function was written assuming the pre-quantized data would arrive in the same transposed layout `[m, k//2, num_experts]` that `scaled_fp4_grouped_quantize` produces. But DeepEP's NVFP4 dispatch outputs data in the standard `[num_experts, m, k]` layout. The CuteDSL code does not permute or reshape the DeepEP output before unpacking.

Specifically:
- **flashinfer_cutedsl_moe.py:86-89**: Assumes `a_q` is `[m, k//2, num_experts]` but receives `[num_experts, m, k]`
- **sglang's `forward_flashinfer_cutedsl`** (ep_moe/layer.py:316-322): Passes DeepEP output directly without layout conversion -- this is also missing the needed transpose, but the docstring of `flashinfer_cutedsl_moe_masked` (line 43-44) documents the expected shape as `[num_experts, m, k // 2]` which contradicts the code at line 88.

There is a **secondary inconsistency**: the docstring at line 43-44 says quantized input should be `[num_experts, m, k // 2]`, but the code at line 88 unpacks as `[m, k // 2, num_experts]`. The docstring matches DeepEP's output convention; the code matches `scaled_fp4_grouped_quantize`'s output convention. They disagree.

## Affected Code Locations

| File | Line(s) | Issue |
|------|---------|-------|
| `sglang/.../flashinfer_cutedsl_moe.py` | 84-89 | Unpacks pre-quantized a_q as `[m, k//2, E]` but DeepEP sends `[E, m, k]` |
| `sglang/.../flashinfer_cutedsl_moe.py` | 43-44 | Docstring says `[num_experts, m, k//2]` but code expects `[m, k//2, num_experts]` |
| `sglang/.../ep_moe/layer.py` | 316-322 | Passes DeepEP output directly without layout conversion |
| `flashinfer/.../fp4_quantization.py` | 543-545 | `scaled_fp4_grouped_quantize` applies `permute(1,2,0)` creating the transposed convention |

## Suggested Fix

The fix should be in `flashinfer_cutedsl_moe.py`, in the pre-quantized path (lines 84-89). When `hidden_states[1] is not None`, the code needs to convert from DeepEP's `[E, m, k]` layout to the kernel's expected `[m, k//2, E]` layout:

```python
if hidden_states[1] is not None:
    a_q = hidden_states[0].view(torch.uint8)
    a_q_sf = hidden_states[1].view(torch.float8_e4m3fn)
    # DeepEP provides [num_experts, m, k] in uint8 (after uint32->uint8 view)
    # But the kernel expects [m, k//2, num_experts] layout
    # Need to: 1) reshape last dim from k to k//2 (reinterpret FP4 packing)
    #          2) permute to [m, k//2, num_experts]
    num_experts, m, k = a_q.shape  # Fix: unpack in correct order
    # ... then permute a_q to [m, k//2, num_experts] if needed by kernel
```

However, there is a deeper question: the DeepEP uint32 output `[E, M, hidden//4]` viewed as uint8 becomes `[E, M, hidden]`. But `scaled_fp4_grouped_quantize` returns `[m, k//2, E]` where the last dim of the data is `k//2`, not `k`. The DeepEP output has `hidden` bytes per token (= `k` bytes = `2*(k//2)` FP4-packed bytes), while the kernel path expects `k//2` bytes per token. This means the DeepEP NVFP4 packing format might differ from flashinfer's FP4 packing format -- the fix may require not just a permute but also a repacking step, or the formats may actually be compatible just with different interpretation of the last dimension.

The cleanest fix is likely in sglang's integration layer (`ep_moe/layer.py:forward_flashinfer_cutedsl` or `modelopt_quant.py:apply_without_routing_weights`) to convert DeepEP's output to the layout that `flashinfer_cutedsl_moe_masked` expects before calling it.
