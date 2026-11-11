# Original BGD and VG-BGD source-first pilot runbook

## Installation and source integrity

Clone this repository on a machine with Python >=3.10. Install the modern project dependencies, not the 2019 upstream requirements.

    python -m pip install -e '.[test,plot]'
    python -m pytest tests/test_upstream_parity.py tests/test_proposal_diffusion.py tests/test_proposal_detector.py tests/test_proposal_calibration.py -q

## Baseline reference

The original backend is explicitly selected in configs/original_bgd_balanced_reference.json. This is the controlled five-domain experiment and **not** the published ten-domain original-paper reproduction.

    python -m drift_aware_bgd run --config configs/original_bgd_balanced_reference.json --eval-split validation

## Frozen stationary calibration

Diagnostic CUSUM mode is enabled as an instrumentation class but its detector decisions are disabled; this records the same lagged evidence without adaptive learning. Run stationary reference seeds independent of the confirmatory study.

    python -m drift_aware_bgd run --config configs/proposal_stationary_calibration.json --eval-split validation
    python -m drift_aware_bgd calibrate-cusum --run-dir results/proposal_stationary_calibration --output results/calibration/proposal_cusum.json --min-observations 500

## Proposal-exact adaptive pilot

Enable the frozen detector via the calibration file. Use a new output directory and explicitly select the pinned original optimizer backend.

    python -m drift_aware_bgd run --config configs/reference.json --bgd-backend original --cusum-calibration results/calibration/proposal_cusum.json --method proposal_selective --transition 200 --output results/pilot_vg_bgd_proposal --eval-split validation

Run the same stream and seed with --method none, proposal_global, and proposal_constant as declared comparisons. The constant diffusion strength/level must be frozen from separate validation data, not after inspecting held-out results.

## Scientific restrictions

- All proposed CUSUM parameters and calibration summaries must be validated and frozen before confirmatory test evaluation.
- Do not use hidden source-domain labels, ramp positions or oracle drift indicators for model decisions.
- Source-authoritative adapter uses the original posterior update but a modern, separately-seeded sampling stream.
- Do not mix results from independent and original backends without explicit method identities.
- No scientific results are represented by merely providing the commands above.
