#!/bin/bash
# Wrapper: rebuild DeepEP + reinstall sglang from lustre source
# DeepEP rebuild failure is non-fatal (router processes don't need it)
set -eux

echo "=== Step 1/2: Rebuild DeepEP ==="
bash /configs/rebuild-deepep.sh

echo "=== Step 2/2: Reinstall sglang from source ==="
bash /configs/reinstall-sglang-from-source.sh
