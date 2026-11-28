#!/usr/bin/env bash
set -o pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 2
.venv/bin/python scripts/research_recovery/run_rng_component_factorial.py 2>&1 | tee results/research_recovery/calibration_diagnostics/rng_component_factorial_v2.log
