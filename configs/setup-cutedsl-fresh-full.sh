#!/bin/bash
# Full fresh setup: rebuild DeepEP from source + sglang reinstall + cutlass fix
# Use when cached DeepEP .so doesn't work (e.g., 'named symbol not found')
set -eux

echo "=== Step 1/3: Rebuild DeepEP from source ==="
bash /configs/rebuild-deepep.sh

echo "=== Step 2/3: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh

echo "=== Step 3/3: Fix nvidia-cutlass-dsl ==="
pip uninstall -y nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base nvidia-cutlass-dsl-libs-cu12 nvidia-cutlass-dsl-libs-cu13 nvidia-cutlass 2>&1 || true
SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
rm -rf "$SITE_PACKAGES/nvidia_cutlass_dsl"* 2>/dev/null || true
rm -rf "$SITE_PACKAGES/cutlass"* 2>/dev/null || true
rm -f "$SITE_PACKAGES/nvidia_cutlass"*.pth 2>/dev/null || true
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true
pip install nvidia-cutlass-dsl --break-system-packages 2>&1

echo "=== Verify ==="
python3 -c "import cutlass; print(f'cutlass: {cutlass.__file__}')" 2>&1 || echo "WARNING: cutlass import failed"
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir: OK')" 2>&1 || echo "WARNING: cutlass._mlir failed"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')" 2>&1 || echo "WARNING: flashinfer.cute_dsl failed"
python3 -c "import deep_ep; print('deep_ep: OK')" 2>&1 || echo "WARNING: deep_ep failed"
echo "=== Fresh full setup complete ==="
