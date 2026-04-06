#!/bin/bash
# Ultra-fast setup: use cached DeepEP build + cutlass fix
# Pre-requirement: run build-deepep-cache.sh once to create the cache
set -eux

CACHE_DIR="/root/lustre/projects/qwen3.5/deepep-cache"

echo "=== Step 1/2: Install cached DeepEP ==="
if [ -d "$CACHE_DIR/DeepEP" ]; then
    echo "Using cached DeepEP build from $CACHE_DIR"
    # Copy the built source tree over the container's DeepEP
    cp -a "$CACHE_DIR/DeepEP/." /sgl-workspace/DeepEP/
    # Reinstall without building (source already compiled)
    cd /sgl-workspace/DeepEP
    pip install -e . --no-build-isolation --no-deps 2>&1 | tail -5
    python3 -c "import deep_ep; print('deep_ep cached install: OK')"
else
    echo "No cache found, building from scratch..."
    bash /configs/rebuild-deepep.sh
    # Save to cache
    echo "Saving build cache..."
    mkdir -p "$CACHE_DIR"
    cp -a /sgl-workspace/DeepEP/. "$CACHE_DIR/DeepEP/"
    echo "Cache saved to $CACHE_DIR/DeepEP"
fi

echo "=== Step 2/2: Fix cutlass ==="
pip uninstall -y nvidia-cutlass 2>&1 || true
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true

echo "=== Verify ==="
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir: OK')" 2>&1 || echo "WARNING: cutlass._mlir failed"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')" 2>&1 || echo "WARNING: flashinfer.cute_dsl failed"
python3 -c "import deep_ep; print('deep_ep: OK')" 2>&1 || echo "WARNING: deep_ep failed"
echo "=== Cached setup complete ==="
