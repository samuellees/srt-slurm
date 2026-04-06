#!/bin/bash
# Wrapper: rebuild DeepEP (kNumMaxTopK=16) + reinstall sglang
set -eux

echo "=== Step 1/2: Rebuild DeepEP (kNumMaxTopK=16) ==="
bash /configs/rebuild-deepep-topk16.sh

echo "=== Step 2/2: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh
