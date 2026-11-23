#!/usr/bin/env bash
set -uo pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD
source .venv/bin/activate
{
  echo "START_UTC=$(date -u +%FT%TZ)"
  python -m pip install -e ".[test,stats,plot]" || exit $?
  python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")' || exit $?
  python -m pytest -q tests/test_bc_repair_semantics.py tests/test_bc_detector_campaign.py tests/test_bc_global_q_followup.py || exit $?
  python -m compileall -q src tests scripts || exit $?
  bash scripts/run_source_first_pipeline.sh verify || exit $?
} 2>&1 | tee results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/verification_parallel_final_20261120.log
rc=${PIPESTATUS[0]}
echo "VERIFY_EXIT=$rc"
echo "END_UTC=$(date -u +%FT%TZ)"
exit "$rc"
