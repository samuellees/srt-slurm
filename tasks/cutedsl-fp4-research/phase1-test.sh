#!/bin/bash
# Phase 1: CuteDSL Functional Test - Run inside container
set -eux

echo "=== Phase 0: Environment Check ==="
pip show sglang 2>&1 | grep Version
pip show flashinfer-python 2>&1 | grep Version
pip show flashinfer-cubin 2>&1 | grep Version
nvcc --version 2>&1 | tail -1
python3 -c "import torch; print(f'torch.cuda: {torch.version.cuda}')"
pip show nvidia-cutlass-dsl 2>&1 | grep Version

echo "=== Fix cutlass (remove old nvidia-cutlass shadowing nvidia-cutlass-dsl) ==="
pip uninstall -y nvidia-cutlass 2>&1 || true
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true

echo "=== Verify cutlass MLIR ==="
python3 -c "import cutlass; print(f'cutlass: {cutlass.__file__}')"
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir.dialects.cute: OK')"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')"

echo "=== Check sglang cutedsl support ==="
grep -r "flashinfer_cutedsl" /usr/local/lib/python3.12/dist-packages/sglang/ 2>/dev/null | head -20 || echo "no matches"
python3 -c "from sglang.srt.layers.moe.flashinfer_cutedsl_moe import FlashInferCuteDSLMoE; print('FlashInferCuteDSLMoE: OK')" 2>&1 || echo "import failed"

echo "=== Phase 0 Complete ==="
