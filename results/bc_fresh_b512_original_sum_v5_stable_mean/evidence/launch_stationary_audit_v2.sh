#!/usr/bin/env bash
set -uo pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD
source .venv/bin/activate
{
  echo "START_UTC=$(date -u +%FT%TZ)"
  python results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/run_stationary_audit_v2.py || exit $?
} 2>&1 | tee results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/stationary_audit_runs_v2_20261120.log
rc=${PIPESTATUS[0]}
echo "AUDIT_RUNS_EXIT=$rc"
echo "END_UTC=$(date -u +%FT%TZ)"
exit "$rc"
