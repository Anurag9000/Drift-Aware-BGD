# Validation-only calibration and no-retuning audit for passive detectors

Page–Hinkley, River ADWIN and the Bayesian predictive-reset detector now
have a common frozen stationary-alarm operating-point protocol. This is
separate from the original VG-BGD three-signal CUSUM calibration.

The calibration command requires at least three independent, fully
validated, completed stationary **validation** runs with at least 3,000
prequential minibatches in total. It rejects changing the model,
detector/diffusion policies, dataset protocol, source revision or randomly
reusing training/model seeds.

Example for Page–Hinkley:

```bash
python -m drift_aware_bgd calibrate-passive \
 --detector page_hinkley \
 --run-dir results/passive_stationary_9703 \
 --run-dir results/passive_stationary_9704 \
 --run-dir results/passive_stationary_9705 \
 --candidates 2,5,10,20 \
 --target-fpr 1.0 \
 --output results/calibration/page_hinkley_threshold.json

python -m drift_aware_bgd audit-passive \
 --calibration results/calibration/page_hinkley_threshold.json \
 --run-dir results/passive_stationary_9706 \
 --run-dir results/passive_stationary_9707 \
 --output results/calibration/page_hinkley_independent_audit.json
```

The threshold selector evaluates the complete predeclared candidate grid
on stationary validation NLL traces, counts alarms per 1,000 examples of
online minibatch feedback, and refuses the calibration when no candidate
satisfies the predeclared target. For Page–Hinkley/BOCPD, among feasible
candidates it picks the smallest threshold (higher sensitivity); for
ADWIN it picks the largest feasible delta. The selected parameters and
per-candidate alarm results are persisted with source and trace hashes.

For Bayesian predictive-reset:

```bash
python -m drift_aware_bgd calibrate-passive \
 --detector bocpd \
 --run-dir results/passive_stationary_9703 \
 --run-dir results/passive_stationary_9704 \
 --run-dir results/passive_stationary_9705 \
 --candidates 0.2,0.4,0.6,0.8 \
 --bocpd-hazard 0.01 --bocpd-prior-mean 1.0 \
 --bocpd-prior-kappa 1.0 --bocpd-prior-alpha 2.0 \
 --bocpd-prior-beta 1.0 --bocpd-max-hypotheses 256 \
 --output results/calibration/bocpd_threshold.json
```

An independent audit requires at least two new stationary validation
runs covering at least 2,000 minibatches, disjoint from the calibration
source model and training-stream random seeds. It never retunes a
threshold. If the frozen alarm budget is not attained, the audit reports
the failure and exits unsuccessfully rather than claiming validation.

These are **passive detector operating-point audits**. Matching false
alarm budgets does not make them closed-loop VG-BGD algorithms, and
calibrating from stationary traces alone cannot prove high recall or
short delay under actual drift. That needs independent postcalibration
drift trials; no hardware experiments are run by creating this workflow.
