# Scientific suite completeness audits

`audit-plan` audits the declared method pairing and (unless `--plan-only`)
independently checks every planned run using `validate_run`. A plan-only
success proves that specified method cells have been planned, **not** that any
training, calibration or scientific evaluation has succeeded.

Examples:

```bash
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/transients.jsonl \
  --required-methods none,constant,uniform,selective --plan-only
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/proposal.jsonl \
  --required-methods none,proposal_constant,proposal_global,proposal_selective
```

Pairing uses the complete configuration except output directory, checkpoint
cadence, device and the BGD diffusion method. This is intentionally strict;
different optimizers, model architectures and detector protocols are not
automatically called equivalent. A separate explicitly defined cross-family
comparison protocol is required for FOO-VB/VBS and point estimators.

The report includes missing treatment cells, unexpected methods, missing
runs, scientific-invalid runs and duplicate output paths. Confirmatory
reports must require `complete: true` with `plan_only: false`.

## Whole-grid omission guard

Pair completeness among observed strata alone cannot detect deletion of an
entire rate/severity/seed condition. Pass `--expected-jobs` and
`--expected-strata` from the frozen study specification. For the original
primary 300-job grid these are 300 and 75, respectively.

```bash
python -m drift_aware_bgd audit-plan \
 --plan-path results/plans/proposal.jsonl \
 --required-methods none,proposal_constant,proposal_global,proposal_selective \
 --expected-jobs 300 --expected-strata 75
```

Use `--plan-only` only for planning coverage; it never certifies training.

## Detector-only BGD baseline pairing

Use `--method-dimension detector` when comparing the plain BGD control
(`detector=off`) against passive EMA or frozen CUSUM (all with
`diffusion=none`). The detector is removed from the pairing key because it
is the experimental treatment; all model, stream, seeds, optimizer,
diffusion and evaluator settings remain paired.

```bash
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/bgd_controls.jsonl \
  --method-dimension detector \
  --required-methods bgd_plain,bgd_passive_ema \
  --expected-jobs 4 --expected-strata 2 --plan-only
```

The default `--method-dimension diffusion` retains the original diffusion
comparison logic. Never substitute detector-only pairing for a cross-optimizer
comparison, which requires separately justified statistical matching.
