#!/bin/bash
# Wrapper: rebuild DeepEP + reinstall sglang + install cutlass for CuteDSL
set -eux

echo "=== Step 1/3: Rebuild DeepEP ==="
bash /configs/rebuild-deepep.sh

echo "=== Step 2/3: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh

echo "=== Step 3/3: Fix nvidia-cutlass-dsl (CuTe DSL with MLIR bindings for CuteDSL MoE) ==="
# nvidia-cutlass-dsl provides cutlass._mlir.dialects.cute needed by flashinfer.cute_dsl
# BUG: pip upgrade from 4.3.5->4.4.2 breaks the .pth file (NVIDIA/cutlass#3132)
# Workaround: fully uninstall all cutlass packages, clean stale files, then reinstall

# 1. Uninstall all cutlass-related packages to start clean
pip uninstall -y nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base nvidia-cutlass-dsl-libs-cu12 nvidia-cutlass-dsl-libs-cu13 nvidia-cutlass 2>&1 || true

# 2. Clean any stale cutlass files from site-packages (the root cause of #3132)
SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
echo "Cleaning stale cutlass files from $SITE_PACKAGES ..."
rm -rf "$SITE_PACKAGES/nvidia_cutlass_dsl"* 2>/dev/null || true
rm -rf "$SITE_PACKAGES/cutlass"* 2>/dev/null || true
rm -f "$SITE_PACKAGES/nvidia_cutlass"*.pth 2>/dev/null || true
# Also clean user site-packages where old nvidia-cutlass 3.8 may be installed
rm -rf /root/.local/lib/python3.12/site-packages/cutlass* 2>/dev/null || true
rm -rf /root/.local/lib/python3.12/site-packages/nvidia_cutlass* 2>/dev/null || true

# 3. Fresh install of nvidia-cutlass-dsl
pip install nvidia-cutlass-dsl --break-system-packages 2>&1

# 4. Verify the .pth file exists (this is what makes 'import cutlass' work)
echo "=== Checking .pth file ==="
ls -la "$SITE_PACKAGES"/*cutlass*.pth 2>&1 || echo "WARNING: No cutlass .pth file found!"
echo "=== Checking cutlass module location ==="
python3 -c "import cutlass; print(f'cutlass module: {cutlass.__file__}')" 2>&1 || {
    echo "WARNING: import cutlass failed. Attempting manual .pth fix..."
    # Manual fix: find the python_packages dir inside nvidia_cutlass_dsl and add .pth
    CUTLASS_PKG=$(find "$SITE_PACKAGES" -path "*/nvidia_cutlass_dsl*/python_packages" -type d 2>/dev/null | head -1)
    if [ -n "$CUTLASS_PKG" ]; then
        echo "$CUTLASS_PKG" > "$SITE_PACKAGES/nvidia_cutlass_dsl.pth"
        echo "Created manual .pth: $SITE_PACKAGES/nvidia_cutlass_dsl.pth -> $CUTLASS_PKG"
        python3 -c "import cutlass; print(f'cutlass module (after fix): {cutlass.__file__}')" 2>&1
    else
        echo "ERROR: Could not find nvidia_cutlass_dsl python_packages directory"
    fi
}

echo "=== Verifying cutlass MLIR import ==="
python3 -c "import cutlass._mlir.dialects.cute; print('cutlass._mlir.dialects.cute: OK')" 2>&1 || echo "WARNING: cutlass._mlir import failed, CuteDSL may not work"
python3 -c "from flashinfer.cute_dsl.blockscaled_gemm import grouped_gemm_nt_masked; print('flashinfer.cute_dsl: OK')" 2>&1 || echo "WARNING: flashinfer.cute_dsl import failed"
