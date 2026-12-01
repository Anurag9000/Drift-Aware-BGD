# December 1 follow-up: scientific audit and corrective experiments

## Evidence scope

Pinned pre-change source: `76206e133a7f8241329d64337b2e7268f180dd31`.
`primary_run_audit.json` reconciles all 309 Track B logical jobs, including 296 completed metric rows from the scopefix aggregate plus five later FOO-VB summaries. All 301 completed jobs have a tracked summary path. Eight scientific failures remain failures. Twelve historical reuse jobs use an earlier source fingerprint; retain provenance. This is an aggregate-level audit, not a fresh calculation from every raw trace. Run the read-only archive utility for file hashes and complete raw summary extraction, and inspect any absent artifacts separately. Duplicate physical attempts are not independent seeds.

## Findings and remaining original work

- Five domains/four boundaries were explicitly proposed, and B01 actually runs five-domain balanced, fixed-hold and custom-visit streams. Across Track B there are 110 jobs configured with two domains, 196 with five (including stationary controls) and three with ten. No controlled J=3/4/5 scaling study exists in that ledger. B03 has two successful 93,800-update ten-domain paper-profile runs (retention AUC 0.963891/0.961770, final accuracy 0.93772/0.93608) and one numerical failure. Do not imply every configured domain was actually visited in stationary controls. The original reproduction itself is ten-domain.
- Strong linear Permuted-MNIST: abrupt vs R3200 retention AUC 0.9639 vs 0.9736; final accuracy 0.9500 vs 0.9685; NLL 0.0963 vs 0.0875. Five paired seeds at these rates. R50 and R800 have two seeds, not five. Mild/medium near-ceiling results are descriptive.
- Gaussian B02 (five seeds per shift scale, R3200): scale 0.5/1/2/4 gives AUC 0.884212/0.881729/0.872142/0.852139 and final accuracy 0.88128/0.87660/0.86088/0.83516. Shift-scale trend is not a rate comparison.
- Rotated endpoint mixtures at 90 degrees give AUC 0.4152/0.5138/0.8939 at R0/200/3200. Continuous geometric trajectories are different: AUC 0.3423/0.3822 at R200/3200. Do not conflate mixture overlap with drift speed.
- B05 stationary CIFAR competence mean 0.4616 fails the preregistered 0.50 mean threshold. Fifteen additional drift runs were explicitly waived for exploratory work only. Do not promote those results to a confirmatory claim.
- B07 batch size confounds update granularity, sample exposure and computational cost. B08 FOO-VB underperformed in its registered small-network protocol; B09 neural VBS has no directly comparable historical retention AUC. Neither proves general inferiority.
- Passive full detector at R3200 recall 1 but precision 0.077; mean delay 808.2 and FAR 2.52/1000. Surprise+KL precision 0.602 and FAR 0.15/1000. Investigate signal redundancy and closed-loop feedback. Passive calibration does not validate active adaptation.
- B11 frozen std, uniform mean scaling, mean-only and SGD ablations indicate importance of the BGD mechanism; one mean-only seed failed. B12 conditional conflict is intrinsically harder than nuisance drift; these are not magnitude-matched distribution pairs.
- Preserve original numerical failures B01-120, B01-130, B03-s2019, B10-diagnostic-mc2, B10-diagnostic-mc4, B10-diagnostic-scale-06-eta-03, B11-mean_only-s9711, B16-target-domain4-s10505. Eight separate stabilization variants completed with changed settings; no replacement of original failures. They address observed instability but do not prove root cause or a universal fix.
- Auxiliary work: A01 analytical reference is static Bayes; A03 checkpoint probes partial and small; A04 recurrence results are not independent per-event replications; A05 target references partial (domain 4 failure); A06 historical aggregate stale before reconciliation; A07 analytical limits; A08 historical inference audit not run in archived completion state; A09 profiling 33/35; A10 analytical offline references, not neural joint-training upper bounds.

## Mechanisms

The original proposal-compatible policy is preserved as a separate comparator. The repository already had bounded CUSUM (cap 100), likelihood-only KL, nonlinear power gating, gradient zero-norm handling and stable BGD algebra. The issue is windup above activation high, not an actually unbounded implementation.

New opt-in anti-windup clamps at activation high and leakage makes accumulation forget past evidence. New diffusion limits bound relative precision discount Q/(v+Q), lifetime sum of injected variance in initial-variance units, and additional diffusion under a prior variance ceiling. They never actively decrease an already larger posterior variance. Exhausted budget is bitwise no-op. Telemetry records relative variance, precision discount, entropy increase, process-only KL and budget scale. Global lifetime budget does not prove parameter-wise retention; power gating with zero floor can under-adapt confidently wrong weights. These remain empirical hypotheses.

Corrected default candidate: likelihood-only KL; leak .95; anti-windup; power gate exponent 2 with zero floor; per-update precision discount <=.02; cumulative variance budget 1 times total initial variance; prior variance ratio 4; alpha .001. Each is a predeclared experimental choice, not a fitted optimum. The original BGD .06/1 and stable .015/.1 are distinct baselines. Causal effect of active diffusion must be compared to the same stable BGD, not attributed to the hyperparameter change.

## Ledger and execution

905 logical jobs; 19,078,600 updates and approximately 190,786,000 sampled training backwards at K=10, excluding prediction and validation costs. Count is planned, not completed. All runs validation-only. Do not infer test-set performance or promote these exploratory cohorts after seeing outcomes.

| Block | Jobs | Purpose |
|---|---:|---|
| C00 | 7 | Disjoint normalizer/threshold/passive audit stationary cohorts |
| C01 | 30 | Development independent Q calibration and candidate diagnosis |
| C02 | 38 | Closed-loop stationary effects |
| C03 | 180 | J=2,3,4,5,10,20; equal exposure per domain, R=0/800 |
| C04 | 150 | Fixed total 19,980 updates; J=2,3,4,10,20; R=0/800 |
| C05 | 130 | Core five-domain rate study including constant-Q |
| C06 | 90 | One-factor and mechanism ablations |
| C07 | 120 | Recurrence, rapid switches, pulses, noise, dwell, ramps |
| C08 | 24 | Diffusion strength screening |
| C09 | 14 | Independent rotated/Gaussian stationary detector calibration |
| C10 | 10 | Independent corrected Q-dose development per dataset/rate |
| C11 | 12 | Cross-benchmark closed-loop stationary auditing |
| C12 | 100 | Rotated 90-degree mixtures and Gaussian scale 2 active comparisons |

All training conditions use explicit IDs; no oracle. C03 and C04 answer distinct estimands: fixed per-domain exposure changes horizon with J; fixed horizon reduces per-domain exposure as J increases. Never pool them. Repeated visits to old domains differ from new-domain scaling. Boundary-level analysis clusters by run. The constant policy uses independently fitted corrected-candidate dose, not a guarantee of equal realized dose. Compare actual dose and report mismatch. Failed calibrations block dependent jobs; passive-gate failures and active closed-loop alarms must be reported, not interpreted as validation. This exploratory script does not enforce a confirmatory promotion gate.

```bash
python -m pip install -e .
python scripts/audit_drift_archive.py --verify-traces
python scripts/run_drift_followup.py --phase preflight
python -m pytest -q tests/test_followup_safeguards.py
bash scripts/run_drift_followup.sh --data-root /path/to/data --device cuda
```

For staged execution use `--phase calibration`, `--phase fit`, `--phase development`, `--phase budget`, `--phase closed_loop`, `--phase main`, `--phase report`. Use `--job-id` for an individual job; `--block` for a phase subset. Use the same output-root, device and checkout for a resumed job. No datasets are downloaded by the runner. Receipts bind the source, ledger, manifest and runner. Do not run concurrent calibration fitting while training is reading those receipts. Existing scientific failures are not automatically retried. A new experimental setting is a new logical job.

## Not yet resolved

Actual execution and tests on the new branch are required. The additional budget constraints are optional candidates, not proven improvements. Archive rehashing and complete trace analysis have not been executed in this session. Active continuous rotation, broader Gaussian magnitudes, CIFAR competence recovery, stochastic batch-pure versus within-batch mixture control, exact temporally/spatially matched-Q ablations, MESU and other prior-art comparisons, missing original auxiliary experiments, and confirmatory holdout analysis remain open. Do not use the ledger as evidence of completing those experiments. No historical result files were changed.
