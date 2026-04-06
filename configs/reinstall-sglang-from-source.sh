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

pip install -e python --no-build-isolation 2>&1

# Install flashinfer-jit-cache matching flashinfer 0.6.6 (not on PyPI, needs flashinfer index)
pip install flashinfer-jit-cache==0.6.6 --index-url https://flashinfer.ai/whl/cu129 2>&1

echo "=== sglang reinstall complete ==="
python3 -c "import sglang; print(f'sglang {sglang.__version__} installed from {sglang.__file__}')"
