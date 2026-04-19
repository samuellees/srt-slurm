#!/bin/bash
# Reinstall sglang from lustre source to pick up local modifications
# (e.g., decode.py wait-all-prefill patch)
set -eux

SGLANG_SRC="/root/lustre/projects/qwen3.5/sglang-stage-buffer"

if [ ! -d "$SGLANG_SRC/python" ]; then
    echo "ERROR: sglang source not found at $SGLANG_SRC"
    exit 1
fi

echo "=== Reinstalling sglang from source: $SGLANG_SRC ==="
cd "$SGLANG_SRC"

# Uninstall existing flashinfer to avoid version mismatch with new sglang
pip uninstall -y flashinfer-python flashinfer-cubin flashinfer-jit-cache 2>&1 || true

# Clean up residual flashinfer cubin symlinks that cause FileExistsError on reinstall
CUBIN_DIR=$(python3 -c "import site; print(site.getsitepackages()[0])" 2>/dev/null)/flashinfer_cubin
if [ -d "$CUBIN_DIR" ]; then
    echo "Cleaning residual flashinfer_cubin at $CUBIN_DIR"
    rm -rf "$CUBIN_DIR"
fi

pip install -e python --no-build-isolation 2>&1

# Install flashinfer-jit-cache matching flashinfer 0.6.6 (not on PyPI, needs flashinfer index)
# pip install flashinfer-jit-cache==0.6.7.post2 --index-url https://flashinfer.ai/whl/cu129 2>&1
pip install flashinfer-jit-cache==0.6.6 --index-url https://flashinfer.ai/whl/cu129 2>&1

echo "=== sglang reinstall complete ==="
python3 -c "import sglang; print(f'sglang {sglang.__version__} installed from {sglang.__file__}')"

# Pre-create flashinfer trtllm cubin symlinks in single process to avoid
# multi-rank race condition (FileExistsError in ensure_symlink)
echo "=== Pre-warming flashinfer trtllm cubin symlinks ==="
python3 -c "
try:
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
    get_trtllm_moe_sm100_module()
    print('flashinfer trtllm cubin symlinks created successfully')
except Exception as e:
    print(f'flashinfer cubin pre-warm failed (non-fatal): {e}')
" 2>&1 || true
