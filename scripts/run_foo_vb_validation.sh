#!/usr/bin/env bash
# Independent experimental FOO-VB validation, never the VG-BGD primary matrix.
set -euo pipefail
MODE="${1:-smoke}"
DEVICE="${DEVICE:-auto}"
case "$MODE" in
  smoke)
    python -m pytest -q tests/test_foo_vb_math.py \
      tests/test_foo_vb_matrix.py tests/test_foo_vb_training.py
    python -m drift_aware_bgd ensure-run \
      --config configs/foo_vb_synthetic_smoke.json \
      --eval-split validation --device cpu
    python -m drift_aware_bgd validate results/foo_vb_integration_smoke
    ;;
  pilot)
    python -m pytest -q tests/test_foo_vb_math.py \
      tests/test_foo_vb_matrix.py tests/test_foo_vb_training.py
    python -m drift_aware_bgd ensure-run \
      --config configs/foo_vb_mnist_pilot.json \
      --eval-split validation --device "$DEVICE"
    python -m drift_aware_bgd validate results/foo_vb_mnist_pilot
    ;;
  *)
    echo "Usage: $0 smoke|pilot ; DEVICE=cuda to require GPU" >&2
    exit 2
    ;;
esac
