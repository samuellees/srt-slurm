#!/bin/bash
# Wrapper: rebuild DeepEP (kNumMaxTopK=11, PR #20413) + reinstall sglang
set -eux

echo "=== Step 1/2: Rebuild DeepEP (kNumMaxTopK=11) ==="
bash /configs/rebuild-deepep-topk11.sh

echo "=== Step 2/2: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh
