#!/usr/bin/env bash
set -uo pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD
source .venv/bin/activate
{
 echo "START_UTC=$(date -u +%FT%TZ)"
 python scripts/run_bc_q_parallel.py || exit $?
} 2>&1 | tee results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/q_parallel_final_20261120.log
rc=${PIPESTATUS[0]}
echo "Q_STAGE_EXIT=$rc"
echo "END_UTC=$(date -u +%FT%TZ)"
exit "$rc"
