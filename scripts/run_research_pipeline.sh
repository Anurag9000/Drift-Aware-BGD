#!/usr/bin/env bash
set -euo pipefail
# Explicit user-invoked pipeline. Full main stage may be computationally expensive.
TIER="${1:-pilot}"
ROOT="${DRIFT_BGD_ROOT:-results}"
SEEDS="${DRIFT_BGD_SEEDS:-}"
LIMIT="${DRIFT_BGD_LIMIT:-0}"
DEVICE="${DRIFT_BGD_DEVICE:-auto}"
EVAL_SPLIT="${DRIFT_BGD_SPLIT:-validation}"
case "$TIER" in pilot|main|baseline|baselines|stress) ;; *) echo "Unknown stage" >&2; exit 2 ;; esac
# Seeds 41-45 are confirmatory; a pilot must not look at them by default.
if [ -z "$SEEDS" ]; then
  if [ "$TIER" = pilot ]; then SEEDS=901; else SEEDS=41,42,43,44,45; fi
fi
python -m drift_aware_bgd download --config configs/reference.json
python -m drift_aware_bgd plan --config configs/reference.json --stage "$TIER" --plan-path "$ROOT/plans/$TIER.jsonl" --output "$ROOT/$TIER" --seeds "$SEEDS" --device "$DEVICE"
python -m drift_aware_bgd run-plan --plan-path "$ROOT/plans/$TIER.jsonl" --limit "$LIMIT" --eval-split "$EVAL_SPLIT"
python -m drift_aware_bgd aggregate --plan-path "$ROOT/plans/$TIER.jsonl" --output "$ROOT/aggregated/$TIER"
python -m drift_aware_bgd analyze --csv "$ROOT/aggregated/$TIER/all_validated_runs.csv" --output "$ROOT/analysis/$TIER"
python -m drift_aware_bgd plots --csv "$ROOT/aggregated/$TIER/all_validated_runs.csv" --output "$ROOT/plots/$TIER"
echo "Finished explicit pipeline stage: $TIER"
