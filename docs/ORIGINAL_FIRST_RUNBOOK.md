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

## Plan and execute the source-original proposal matrix

After generating independent frozen CUSUM statistics as above, the following produces a 12-job one-seed engineering PILOT plan using the source-original network, Xavier initialization, optimizer and the exact proposal methods:

    python -m drift_aware_bgd plan --config configs/original_bgd_balanced_reference.json --cusum-calibration results/calibration/proposal_cusum.json --stage proposal_pilot --seeds 901 --output results/proposal_pilot --plan-path results/plans/proposal_pilot.jsonl
    python -m drift_aware_bgd run-plan --plan-path results/plans/proposal_pilot.jsonl --limit 1 --eval-split validation

The full predeclared method/severity/rate matrix uses --stage proposal --seeds 41,42,43,44,45. Planning must not be confused with completed runs. The default `main` stage still denotes the older exploratory method family.

The constant-diffusion condition is a method only after its average injected-variance budget has been calibrated on independent validation streams. Matching default constant_level or matching mean volatility alone is not proof of equal injected process noise. Do not publish a head-to-head constant-control claim until budget matching is explicitly verified.

Original-paper result reproduction additionally requires historical 10-domain stream length, original full training data and legacy inference/reporting semantics. The five-domain runbook does not replace that validation stage.
