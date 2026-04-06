#!/bin/bash
# Fast setup: only DeepEP rebuild + cutlass fix (no sglang reinstall)
# Use when the container's sglang/flashinfer already supports CuteDSL
set -eux

echo "=== Step 1/2: Rebuild DeepEP with kNumMaxTopK=16 ==="
bash /configs/rebuild-deepep.sh

echo "=== Step 2/2: Fix nvidia-cutlass-dsl ==="
# Uninstall old nvidia-cutlass that shadows nvidia-cutlass-dsl
pip uninstall -y nvidia-cutlass 2>&1 || true

# Clean stale cutlass files
SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true

echo "=== Verify ==="
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir: OK')" 2>&1 || echo "WARNING: cutlass._mlir failed"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')" 2>&1 || echo "WARNING: flashinfer.cute_dsl failed"
python3 -c "import deep_ep; print('deep_ep: OK')" 2>&1 || echo "WARNING: deep_ep failed"
echo "=== Fast setup complete ==="
