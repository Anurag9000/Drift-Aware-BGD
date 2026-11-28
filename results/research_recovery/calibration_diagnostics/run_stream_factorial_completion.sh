#!/usr/bin/env bash
set -u
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 2
source .venv/bin/activate
PYTHON="$PWD/.venv/bin/python"
CONFIG="configs/research_recovery/stationary_global9706_train9707_transform109707_factorial20261124.json"
RUN="results/research_recovery/calibration_diagnostics/stationary_global9706_train9707_transform109707_factorial20261124"
LOG="$RUN.log"
STATUS="results/research_recovery/calibration_diagnostics/stream_factorial_completion_status_20261124.csv"
test ! -e "$LOG" && test ! -e "$STATUS" || { echo "refusing overwrite" >&2; exit 3; }
printf "global_seed,training_seed,transformation_seed,run_dir,run_exit,validation_exit,state\n" > "$STATUS"
"$PYTHON" -m drift_aware_bgd ensure-run --config "$CONFIG" --device cuda --eval-split validation > "$LOG" 2>&1
run_rc=$?
validate_rc=NA
if [ "$run_rc" -eq 0 ]; then
  "$PYTHON" -m drift_aware_bgd validate "$RUN" >> "$LOG" 2>&1
  validate_rc=$?
fi
state=failed
if [ "$run_rc" -eq 0 ] && [ "$validate_rc" -eq 0 ]; then state=completed_validated; fi
printf "9706,9707,109707,%s,%s,%s,%s\n" "$RUN" "$run_rc" "$validate_rc" "$state" >> "$STATUS"
exit "$run_rc"
