#!/bin/bash
# Minimal setup for CuteDSL functional test inside container
set -eux

echo "=== Step 1: Fix cutlass (remove old nvidia-cutlass) ==="
pip uninstall -y nvidia-cutlass 2>&1 || true
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true

echo "=== Step 2: Rebuild DeepEP with kNumMaxTopK=16 ==="
DEEPEP_SRC="/sgl-workspace/DeepEP"
cd "$DEEPEP_SRC"

# Find NVSHMEM
NVSHMEM_DIR=$(find /usr/local -name "nvshmem" -type d -not -path "*/flashinfer*" 2>/dev/null | head -1)
echo "NVSHMEM_DIR=$NVSHMEM_DIR"

# Fix nvshmem symlinks
NVSHMEM_LIB="$NVSHMEM_DIR/lib"
if [ ! -f "$NVSHMEM_LIB/libnvshmem_host.so" ] && [ -f "$NVSHMEM_LIB/libnvshmem_host.so.3" ]; then
    echo "Creating missing nvshmem symlinks..."
    ln -sf libnvshmem_host.so.3 "$NVSHMEM_LIB/libnvshmem_host.so"
fi

# Patch kNumMaxTopK from 8 to 16
echo "Before patch:"
grep 'kNumMaxTop' csrc/kernels/internode_ll.cu | head -5
sed -i 's/kNumMaxTopK[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopK = 16/g' csrc/kernels/internode_ll.cu
sed -i 's/kNumMaxTopk[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopk = 16/g' csrc/kernels/internode_ll.cu
echo "After patch:"
grep 'kNumMaxTop' csrc/kernels/internode_ll.cu | head -5

# Build
TORCH_CUDA_ARCH_LIST="10.0" \
NVSHMEM_DIR="$NVSHMEM_DIR" \
pip install -e . --no-build-isolation 2>&1

echo "=== Step 3: Verify ==="
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir: OK')"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')"
python3 -c "import deep_ep; print('deep_ep: OK')"
echo "=== Setup complete ==="
