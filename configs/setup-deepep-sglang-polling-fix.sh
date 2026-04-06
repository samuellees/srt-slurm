#!/bin/bash
# Wrapper: rebuild DeepEP + reinstall sglang from source + patch decode.py with double-poll fix
set -eux

echo "=== Step 1/3: Rebuild DeepEP ==="
bash /configs/rebuild-deepep.sh

echo "=== Step 2/3: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh

echo "=== Step 3/3: Patch decode.py with double-poll optimization ==="
# Find where sglang decode.py is installed
SGLANG_DECODE=$(python3 -c "import sglang.srt.disaggregation.decode; print(sglang.srt.disaggregation.decode.__file__)")
PATCH_SOURCE="/root/lustre/projects/qwen3.5/srt-slurm/tasks/kv-transfer-speed/python/sglang/srt/disaggregation/decode.py"

if [ ! -f "$PATCH_SOURCE" ]; then
    echo "ERROR: Patch source not found at $PATCH_SOURCE"
    exit 1
fi

echo "Patching $SGLANG_DECODE with $PATCH_SOURCE"
cp "$PATCH_SOURCE" "$SGLANG_DECODE"
echo "=== Polling fix patch applied ==="
