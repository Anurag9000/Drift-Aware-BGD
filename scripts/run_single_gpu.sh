#!/usr/bin/env bash
set -euo pipefail
METHOD="${1:-selective}"
TRANSITION="${2:-200}"
OUTPUT="${3:-results/single_gpu}"
python -m drift_aware_bgd run --config configs/reference.json --device cuda --method "$METHOD" --transition "$TRANSITION" --output "$OUTPUT"
python -m drift_aware_bgd validate "$OUTPUT"
