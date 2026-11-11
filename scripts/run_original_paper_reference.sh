#!/usr/bin/env bash
set -euo pipefail
# Modern original-source-backed emulation, NOT the full 2019 executable.
DEVICE="${1:-cuda}"
python -m drift_aware_bgd run \
  --config configs/original_paper_continuous_10domain.json \
  --device "$DEVICE" --eval-split test
python -m drift_aware_bgd validate results/historical_original_10domain_2019
