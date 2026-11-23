#!/usr/bin/env bash
set -euo pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD
source .venv/bin/activate
python -u results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/post_stablecal_detector.py 2>&1 | tee -a results/bc_fresh_b512_original_sum_v5_stable_mean/evidence/post_stablecal_detector.log
