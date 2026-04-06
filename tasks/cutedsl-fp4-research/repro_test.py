#!/usr/bin/env python3
"""
Minimal reproduction: CuteDSL FP4 MoE shape mismatch with DeepEP NVFP4 dispatch.

This test demonstrates that flashinfer's `flashinfer_cutedsl_moe_masked` has a
shape-interpretation bug in its quantized (pre-quantized) input path. The function
assumes that pre-quantized activations arrive in the transposed layout
[m, k//2, num_experts] (as produced by `scaled_fp4_grouped_quantize`), but DeepEP's
`low_latency_dispatch(use_nvfp4=True)` returns data in [num_experts, m, k] layout.

No GPU or torch required -- we only exercise the shape assertion logic with integers.
"""

import sys


class FakeShape:
    """Simulates tensor shape transformations without needing torch."""
    def __init__(self, shape, dtype_bytes=1, dtype_name="uint8"):
        self.shape = tuple(shape)
        self.dtype_bytes = dtype_bytes
        self.dtype_name = dtype_name

    def view_as_dtype(self, new_dtype_bytes, new_dtype_name):
        """Simulate .view(torch.uint8) or similar -- last dim scales by byte ratio."""
        ratio = self.dtype_bytes // new_dtype_bytes
        new_shape = list(self.shape)
        new_shape[-1] *= ratio
        return FakeShape(new_shape, new_dtype_bytes, new_dtype_name)

    def permute(self, *dims):
        new_shape = tuple(self.shape[d] for d in dims)
        return FakeShape(new_shape, self.dtype_bytes, self.dtype_name)

    def __repr__(self):
        return f"FakeShape({list(self.shape)}, {self.dtype_name})"


# ============================================================================
# Test 1: DeepEP NVFP4 dispatch -> CuteDSL shape mismatch (THE BUG)
# ============================================================================
def test_shape_mismatch_deepep_nvfp4_vs_cutedsl():
    """
    Reproduce the assertion failure:
        AssertionError: w1 last dim * 2 must equal k, got 2048 vs k=2048

    This happens because the CuteDSL code interprets dim-0 of a_q as 'm' but
    DeepEP puts num_experts there.
    """
    print("=" * 70)
    print("TEST 1: DeepEP NVFP4 dispatch -> CuteDSL shape mismatch")
    print("=" * 70)

    # -- Model parameters (Kimi-K2.5-NVFP4 / similar) --
    num_local_experts = 128   # E  (experts on this rank)
    hidden_size       = 4096  # k  (model hidden size)
    intermediate_size = 2048  # n  (MoE intermediate / per-gate dim)
    num_ranks         = 8
    max_dispatch_per_rank = 128
    M = max_dispatch_per_rank * num_ranks  # 1024 tokens per expert buffer

    print(f"\nModel: E={num_local_experts}, hidden={hidden_size}, "
          f"intermediate={intermediate_size}, M={M}")

    # -- DeepEP low_latency_dispatch(use_nvfp4=True) output --
    # From DeepEP buffer.py docstring (line 578-579):
    #   recv_x: [num_local_experts, M, hidden // 4] as uint32
    deepep_data = FakeShape(
        [num_local_experts, M, hidden_size // 4], dtype_bytes=4, dtype_name="uint32"
    )
    # Scale: [32, 4, M//128, 4, hidden//64, num_local_experts] as uint8
    deepep_scale = FakeShape(
        [32, 4, M // 128, 4, hidden_size // 64, num_local_experts],
        dtype_bytes=1, dtype_name="uint8"
    )

    print(f"\nDeepEP NVFP4 dispatch output:")
    print(f"  data (uint32):  {deepep_data}")
    print(f"  scale (uint8):  {deepep_scale}")

    # -- After dispatch_b unpacks tuple (deepep.py line 588-589) --
    # hidden_states = data, hidden_states_scale = scale

    # -- In flashinfer_cutedsl_moe.py --
    # hidden_states = (data, scale) passed to flashinfer_cutedsl_moe_masked
    # Line 84: hidden_states[1] is not None -> quantized path
    # Line 86: a_q = hidden_states[0].view(torch.uint8)
    a_q = deepep_data.view_as_dtype(1, "uint8")
    print(f"\n  a_q = data.view(uint8): {a_q}")

    # Line 88: m, k_by_2, num_experts = a_q.shape
    m_got, k_by_2_got, num_experts_got = a_q.shape
    k_got = k_by_2_got * 2

    print(f"\n  CuteDSL unpacking (line 88): m, k_by_2, num_experts = a_q.shape")
    print(f"    m           = {m_got:6d}  (WRONG - this is actually num_local_experts={num_local_experts})")
    print(f"    k_by_2      = {k_by_2_got:6d}  (WRONG - this is actually M={M})")
    print(f"    num_experts = {num_experts_got:6d}  (WRONG - this is actually hidden_size={hidden_size})")
    print(f"    k = k_by_2*2= {k_got:6d}  (WRONG - should be hidden_size={hidden_size})")

    # -- Weight shapes --
    # w1: [E, 2*n, k//2] uint8 (FP4 packed, 2 values per byte)
    w1_shape = (num_local_experts, 2 * intermediate_size, hidden_size // 2)
    w1_last_dim = w1_shape[-1]

    print(f"\n  w1.shape = {w1_shape}")
    print(f"  w1.shape[-1] = {w1_last_dim}")

    # -- The assertion (line 108) --
    lhs = w1_last_dim * 2
    rhs = k_got
    check = lhs == rhs
    msg = f"w1 last dim * 2 must equal k, got {w1_last_dim} vs k={k_got}"

    print(f"\n  Assertion (line 108): w1.shape[-1] * 2 == k")
    print(f"    {lhs} == {rhs} ? {check}")
    print(f'    Error message: "{msg}"')

    if not check:
        print("\n  >>> ASSERTION FAILS <<<")
        print(f"\n  NOTE: The reported error 'got 2048 vs k=2048' corresponds to")
        print(f"  hidden_size=4096 (so w1[-1]=2048) and M=1024 (so k_by_2=1024, k=2048).")
        print(f"  The message looks confusing because 2048==2048 seems true,")
        print(f"  but the check is 2048*2=4096 != 2048.")
    else:
        print("\n  Assertion passes (unexpected).")

    return not check  # True = bug reproduced


# ============================================================================
# Test 2: Correct path (bf16 dispatch -> scaled_fp4_grouped_quantize on receiver)
# ============================================================================
def test_correct_path_bf16_dispatch():
    """
    Show that the non-NVFP4 dispatch path works correctly because
    scaled_fp4_grouped_quantize transposes the output to [m, k//2, num_experts].
    """
    print("\n" + "=" * 70)
    print("TEST 2: bf16 dispatch -> scaled_fp4_grouped_quantize (correct path)")
    print("=" * 70)

    num_local_experts = 128
    hidden_size       = 4096
    intermediate_size = 2048
    M = 1024

    # When bf16 dispatch: hidden_states[1] is None -> non-quantized path (line 90)
    # hidden_states[0] shape: [num_experts, m, k] bf16
    # Line 91: num_experts, m, k = hidden_states[0].shape
    # Then scaled_fp4_grouped_quantize is called, which:
    #   - Takes [l, m, k] bf16
    #   - Returns output with LOGICAL shape [m, k//2, l] (via permute(1,2,0))
    #   See flashinfer/quantization/fp4_quantization.py line 543-545

    # Simulate scaled_fp4_grouped_quantize output:
    physical = FakeShape([num_local_experts, M, hidden_size // 2], 1, "uint8")
    a_q = physical.permute(1, 2, 0)  # logical: [M, k//2, E]

    print(f"\n  scaled_fp4_grouped_quantize output:")
    print(f"    physical: {physical}")
    print(f"    logical (after permute(1,2,0)): {a_q}")

    m_got, k_by_2_got, num_experts_got = a_q.shape
    k_got = k_by_2_got * 2

    print(f"\n  CuteDSL unpacking: m={m_got}, k_by_2={k_by_2_got}, num_experts={num_experts_got}")
    print(f"    k = {k_got}  (correct: {hidden_size})")

    w1_last_dim = hidden_size // 2
    check = w1_last_dim * 2 == k_got
    print(f"\n  Assertion: {w1_last_dim} * 2 = {w1_last_dim * 2} == {k_got} ? {check}")

    if check:
        print("\n  >>> ASSERTION PASSES (correct) <<<")
    return check


# ============================================================================
# Test 3: Show both layout conventions side by side
# ============================================================================
def test_layout_comparison():
    """
    Compare the two layouts to make the mismatch crystal clear.
    """
    print("\n" + "=" * 70)
    print("TEST 3: Layout comparison")
    print("=" * 70)

    E, M, K = 128, 1024, 4096

    print(f"\nParameters: E={E} experts, M={M} tokens/expert, K={K} hidden_size")

    print(f"\n  DeepEP NVFP4 dispatch output (uint32 -> uint8 view):")
    print(f"    a_q.shape = [{E}, {M}, {K}]  (= [num_experts, m, k])")
    print(f"    CuteDSL reads as [m={E}, k_by_2={M}, num_experts={K}]  <- WRONG!")

    print(f"\n  scaled_fp4_grouped_quantize output (after permute(1,2,0)):")
    print(f"    a_q.shape = [{M}, {K//2}, {E}]  (= [m, k//2, num_experts])")
    print(f"    CuteDSL reads as [m={M}, k_by_2={K//2}, num_experts={E}]  <- CORRECT")

    print(f"\n  The fix needed: when receiving pre-quantized data from DeepEP,")
    print(f"  flashinfer_cutedsl_moe.py must either:")
    print(f"    (a) Permute the DeepEP output from [E,M,K] to [M,K//2,E], or")
    print(f"    (b) Use different unpacking logic for the pre-quantized path")


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    results = []

    results.append(("BUG REPRO", test_shape_mismatch_deepep_nvfp4_vs_cutedsl()))
    results.append(("CORRECT PATH", test_correct_path_bf16_dispatch()))
    test_layout_comparison()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")

    bug_reproduced = results[0][1]
    correct_works = results[1][1]

    if bug_reproduced and correct_works:
        print("\n  Bug confirmed: DeepEP NVFP4 dispatch output has incompatible")
        print("  layout with flashinfer CuteDSL's quantized input path.")
        print("\n  The bf16 dispatch path works because scaled_fp4_grouped_quantize")
        print("  produces the transposed layout [m, k//2, num_experts] that CuteDSL expects.")
        sys.exit(0)
    else:
        print("\n  Unexpected results.")
        sys.exit(1)
