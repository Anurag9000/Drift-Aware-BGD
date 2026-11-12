#!/usr/bin/env bash
set -euo pipefail
# Explicitly experimental online VBS; separate from original BGD/VG-BGD matrix.
MODE="${1:-smoke}"
DEVICE="${DEVICE:-auto}"
python scripts/verify_vbs_integrity.py
case "$MODE" in
  smoke)
    python -m pytest -q tests/test_vbs_beam.py tests/test_vbs_gaussian.py \
      tests/test_vbs_source_integrity.py tests/test_vbs_neural.py \
      tests/test_vbs_artifact_integrity.py \
      tests/test_vbs_result_audit.py
    python -m drift_aware_bgd vbs-neural \
      --config configs/vbs_neural_synthetic_smoke.json --eval-split validation --device cpu --ensure
    python -m drift_aware_bgd vbs-validate results/vbs_neural_synthetic_smoke --replay-heldout
    ;;
  pilot)
    python -m pytest -q tests/test_vbs_neural.py \
      tests/test_vbs_artifact_integrity.py tests/test_vbs_result_audit.py
    python -m drift_aware_bgd vbs-neural \
      --config configs/vbs_neural_mnist_pilot.json --eval-split validation --device "$DEVICE" --ensure
    python -m drift_aware_bgd vbs-validate results/vbs_neural_mnist_pilot --replay-heldout
    ;;
  *)
    echo "Usage: bash scripts/run_vbs_neural.sh smoke|pilot; DEVICE=cuda optional" >&2
    exit 2
    ;;
esac
