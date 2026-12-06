#!/bin/bash
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 90
export PYTHONPATH=/home/anurag24092/Projects/Drift-Aware-BGD/src
export CUDA_VISIBLE_DEVICES=0
/home/anurag24092/Projects/Drift-Aware-BGD/.venv/bin/python /home/anurag24092/Projects/Drift-Aware-BGD/scripts/run_drift_followup.py --phase all --job-id C24-conditional_cycle-R0-stable-s12401 --output-root /home/anurag24092/Projects/Drift-Aware-BGD/results/followup_20261201_focused_fleet_413_attempt4_c24_retry --data-root /home/anurag24092/Projects/Drift-Aware-BGD/data --device cuda > /home/anurag24092/Projects/Drift-Aware-BGD/results/followup_20261201_focused_fleet_413_attempt4_c24_retry/logs/C24-conditional_cycle-R0-stable-s12401.attempt4.log 2>&1
rc=$?
printf '%s\n' "$rc" > /home/anurag24092/Projects/Drift-Aware-BGD/results/followup_20261201_focused_fleet_413_attempt4_c24_retry/worker-exits/C24-conditional_cycle-R0-stable-s12401.attempt4.exit
echo JOB_EXIT=$rc
exec bash --noprofile --norc
