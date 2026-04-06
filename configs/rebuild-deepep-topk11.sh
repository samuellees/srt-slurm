#!/bin/bash
# Rebuild DeepEP with kNumMaxTopK=11 (matching PR #20413 for topk=10 support)
set -eux

echo "=== Rebuilding DeepEP with kNumMaxTopK=11 (PR #20413) ==="

DEEPEP_SRC="/sgl-workspace/DeepEP"

if [ ! -d "$DEEPEP_SRC" ]; then
    echo "ERROR: DeepEP source not found at $DEEPEP_SRC"
    exit 1
fi

cd "$DEEPEP_SRC"

# Find NVSHMEM
NVSHMEM_DIR=$(find /usr/local -name "nvshmem" -type d -not -path "*/flashinfer*" 2>/dev/null | head -1)
if [ -z "${NVSHMEM_DIR:-}" ]; then
    echo "ERROR: NVSHMEM installation not found under /usr/local" >&2
    exit 1
fi
echo "NVSHMEM_DIR=$NVSHMEM_DIR"

# Fix missing nvshmem symlinks
NVSHMEM_LIB="$NVSHMEM_DIR/lib"
if [ ! -f "$NVSHMEM_LIB/libnvshmem_host.so" ] && [ -f "$NVSHMEM_LIB/libnvshmem_host.so.3" ]; then
    echo "Creating missing nvshmem symlinks..."
    ln -sf libnvshmem_host.so.3 "$NVSHMEM_LIB/libnvshmem_host.so"
fi

# Apply kNumMaxTopK=11 patch (PR #20413: supports topk=10, requires kNumMaxTopK >= topk+1=11)
sed -i 's/kNumMaxTopK[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopK = 11/g' csrc/kernels/internode_ll.cu
sed -i 's/kNumMaxTopk[[:space:]]*=[[:space:]]*[0-9][0-9]*/kNumMaxTopk = 11/g' csrc/kernels/internode_ll.cu

# Verify
grep -q "kNumMaxTop. = 11" csrc/kernels/internode_ll.cu && echo "Patch verified: kNumMaxTopK/k=11" || {
    echo "ERROR: kNumMaxTopK patch failed!"; exit 1;
}

TORCH_CUDA_ARCH_LIST="10.0" \
NVSHMEM_DIR="$NVSHMEM_DIR" \
pip install -e . --no-build-isolation 2>&1

echo "=== DeepEP rebuild complete (kNumMaxTopK=11) ==="
python3 -c "import deep_ep; print('deep_ep imported successfully')"
