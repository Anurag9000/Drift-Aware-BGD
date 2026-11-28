#!/usr/bin/env bash
set -u
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 2
source .venv/bin/activate
PYTHON="$PWD/.venv/bin/python"
ROOT=results/research_recovery/calibration_diagnostics
STATUS="$ROOT/stream_factor_split_status_20261124.csv"
test ! -e "$STATUS" || { echo "refusing to overwrite $STATUS" >&2; exit 3; }
printf "global_seed,training_seed,transformation_seed,run_dir,run_exit,validation_exit,state\n" > "$STATUS"
for values in "9707 109706" "9706 109707"; do
  read -r training_seed transformation_seed <<< "$values"
  tag="stationary_global9706_train${training_seed}_transform${transformation_seed}"
  config="configs/research_recovery/${tag}.json"
  run="${ROOT}/${tag}"
  log="${ROOT}/${tag}.log"
  "$PYTHON" -m drift_aware_bgd ensure-run --config "$config" --device cuda --eval-split validation > "$log" 2>&1
  run_rc=$?
  validate_rc=NA
  if [ "$run_rc" -eq 0 ]; then
    "$PYTHON" -m drift_aware_bgd validate "$run" >> "$log" 2>&1
    validate_rc=$?
  fi
  state=failed
  if [ "$run_rc" -eq 0 ] && [ "$validate_rc" -eq 0 ]; then state=completed_validated; fi
  printf "9706,%s,%s,%s,%s,%s,%s\n" "$training_seed" "$transformation_seed" "$run" "$run_rc" "$validate_rc" "$state" >> "$STATUS"
done
