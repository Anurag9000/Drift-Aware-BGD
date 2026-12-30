# Mean process-noise budget matching

The original research's old calibrate-constant command freezes **mean detector
volatility**, which is not an injected-variance-matched comparator and remains
named as such. The proposal's new calibrate-proposal-constant command uses
actual \`added_variance_mean\` from completed original-BGD selective-adaptation
validation runs, separate from the confirmatory five seeds 41–45.

For uniform initial standard deviation sigma0, the proposal-global/constant
policy injects the same Q=sigma0² min(qmax, alpha*c) in each parameter. The
calibrator chooses c so that Q equals the mean per-parameter injected Q
observed on separate selective validation runs. The calibration file records
the source code revision, configuration digests and process-noise trace hashes.
It fails closed for missing steps, invalid numbers, mixed algorithms, the
wrong split, seed overlap or incompatible diffusion parameters.

This matches only the **mean added process noise**. It is not an equal-compute
control by itself, nor does it force equal posterior variance or equal
adaptation outcomes. The five scientific seeds must never be used to fit this
constant.

Example workflow (after validating an independently calibrated selective run):

    python -m drift_aware_bgd calibrate-proposal-constant \
        --run-dir results/validation_selective \
        --output results/calibration/constant_budget.json \
        --min-steps 1000

To plan confirmatory original-BGD proposal studies:

    python -m drift_aware_bgd plan \
        --config configs/original_bgd_balanced_reference.json \
        --cusum-calibration results/calibration/proposal_cusum.json \
        --cusum-audit results/calibration/proposal_cusum_audit.json \
        --closed-loop-audit results/calibration/proposal_closed_loop_audit.json \
        --constant-budget results/calibration/constant_budget.json \
        --stage proposal --seeds 41,42,43,44,45 \
        --plan-path results/plans/proposal_main.jsonl

A proposal pilot without a proven matched constant may use the explicitly
exploratory \`proposal_pilot\` plan. The confirmatory \`proposal\` stage
rejects missing frozen process-noise budget provenance.

## Scope of the equal-budget match

The frozen configurations fit the constant on balanced streams with 200 transition steps at strong severity only. The same value is used in every rate and severity cell, so the total injected variance is matched only in that source condition. Report the realised cumulative process variance per cell and do not describe the constant control as equal-budget elsewhere.
