#!/usr/bin/env bash
set -o pipefail
cd /home/anurag24092/Projects/Drift-Aware-BGD || exit 2
.venv/bin/python scripts/research_recovery/run_pinned_upstream_step_cell.py results/research_recovery/calibration_upstream_step_comparison_manifest_20261124.json 0 > results/research_recovery/calibration_diagnostics/upstream_step_queue9706.log 2>&1 &
p1=$!
.venv/bin/python scripts/research_recovery/run_pinned_upstream_step_cell.py results/research_recovery/calibration_upstream_step_comparison_manifest_20261124.json 1 > results/research_recovery/calibration_diagnostics/upstream_step_queue9707.log 2>&1 &
p2=$!
wait "$p1"; r1=$?; wait "$p2"; r2=$?; printf "worker_exit=%s,%s\n" "$r1" "$r2"; exit $((r1 || r2))
