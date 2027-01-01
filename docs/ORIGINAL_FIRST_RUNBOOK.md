# Original BGD and VG-BGD source-first pilot runbook

## Installation and source integrity

Clone this repository on a machine with Python >=3.10. Install the modern project dependencies, not the 2019 upstream requirements.

    python -m pip install -e '.[test,stats,plot]'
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

    python -m drift_aware_bgd run --config configs/proposal_balanced_run.json --cusum-calibration results/calibration/proposal_cusum.json --method proposal_selective --output results/pilot_vg_bgd_proposal --eval-split validation

The run configuration must share the model and BGD settings of the calibration configuration; `configs/reference.json` does not and is refused.

Run the same stream and seed with --method none, proposal_global, and proposal_constant as declared comparisons. The constant diffusion strength/level must be frozen from separate validation data, not after inspecting held-out results.

**Stability warning.** With the published settings used by these two configurations (`std_init` 0.06, `mean_eta` 1, original initialisation), plain BGD can diverge within 100 steps, and which seeds do so depends on the hardware. On an RTX 3050, 6 of 10 training-stream seeds tried (1, 3, 4, 5, 6, 42) diverged at `mean_eta` 1 and nine of nine completed at 0.5. On a Tesla V100 with model seed 9701, 4 of 10 (3, 5, 7, 8) diverged at `mean_eta` 1 and 1 of 10 (3) at 0.5, so a smaller factor reduces divergence but does not rule it out. The run configuration uses seed 901, the seed reserved for engineering runs, for both the model and the training stream. Decide the learning-rate factor on validation data before the study, apply it to the calibration and run configurations alike, and report every diverged run.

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

The full predeclared method/severity/rate matrix uses --stage proposal --seeds 41,42,43,44,45, and also requires --constant-budget, --cusum-audit and --closed-loop-audit; planning refuses without them. Planning must not be confused with completed runs. The default `main` stage still denotes the older exploratory method family.

The constant-diffusion condition is a method only after its average injected-variance budget has been calibrated on independent validation streams. Matching default constant_level or matching mean volatility alone is not proof of equal injected process noise. Do not publish a head-to-head constant-control claim until budget matching is explicitly verified.

Original-paper result reproduction additionally requires historical 10-domain stream length, original full training data and legacy inference/reporting semantics. The five-domain runbook does not replace that validation stage.
