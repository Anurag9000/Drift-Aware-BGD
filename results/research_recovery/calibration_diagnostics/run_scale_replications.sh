#!/usr/bin/env bash
set -u
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 2
source .venv/bin/activate
PYTHON="$PWD/.venv/bin/python"
ROOT=results/research_recovery/calibration_diagnostics
STATUS="$ROOT/scale_replication_status_20261124.csv"
test ! -e "$STATUS" || { echo "refusing to overwrite $STATUS" >&2; exit 3; }
printf "seed,std_init,run_dir,run_exit,validation_exit,state\n" > "$STATUS"
for seed in 9708 9709 9710 9711 9712; do
  for scale in 0p06 0p015; do
    config="configs/research_recovery/stationary_scale_replication_seed${seed}_std${scale}.json"
    run="${ROOT}/stationary_scale_replication_seed${seed}_std${scale}"
    log="${ROOT}/stationary_scale_replication_seed${seed}_std${scale}.log"
    "$PYTHON" -m drift_aware_bgd ensure-run --config "$config" --device cuda --eval-split validation > "$log" 2>&1
    run_rc=$?
    validate_rc=NA
    if [ "$run_rc" -eq 0 ]; then
      "$PYTHON" -m drift_aware_bgd validate "$run" >> "$log" 2>&1
      validate_rc=$?
    fi
    state=failed
    if [ "$run_rc" -eq 0 ] && [ "$validate_rc" -eq 0 ]; then state=completed_validated; fi
    printf "%s,%s,%s,%s,%s,%s\n" "$seed" "$scale" "$run" "$run_rc" "$validate_rc" "$state" >> "$STATUS"
  done
done
