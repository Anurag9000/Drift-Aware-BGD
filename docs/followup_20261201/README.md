# Unified single-seed follow-up campaign

This revision supersedes the 905-row exploratory ledger; original ledger remains in Git history (blob ead13c2f201eb48ab261703f6c8516767e5b0a63). Exactly one training RNG realization per registered experimental condition, with separate calibration/development/audit/reference/evaluation identities. No multi-seed significance or confirmatory claims. Historical results are untouched. New output root prevents receipt collisions. Counts refer to logical planned training jobs, not completion. Exact physical reuse aliases in manifest. 

| Block | Jobs | Scope |
|---|---:|---|
| C00 | 3 | Detector calibration |
| C01 | 15 | Development |
| C02 | 19 | Stationary active |
| C03 | 36 | Domain scaling fixed exposure |
| C04 | 30 | Domain scaling fixed horizon |
| C05 | 26 | Core rates |
| C06 | 30 | Mechanisms |
| C07 | 40 | Stress |
| C08 | 8 | Strength |
| C09 | 6 | Cross calibration |
| C10 | 5 | Cross dose development |
| C11 | 6 | Cross stationarity |
| C12 | 20 | Cross active |
| C13 | 4 | Original-protocol calibration |
| C14 | 15 | Original dose development |
| C15 | 60 | Frozen one-seed heldout original matrix |
| C16 | 82 | Rate/severity/ramp/dwell |
| C17 | 3 | Trajectory calibration |
| C18 | 78 | Rotation angles/trajectory |
| C19 | 54 | Gaussian magnitudes |
| C20 | 7 | CIFAR competence/calibration |
| C21 | 60 | CIFAR active conditional |
| C22 | 12 | Batch-pure mixture |
| C23 | 48 | Batch and MC controls |
| C24 | 29 | Frequency, chunks, corruption and Gaussian construction |
| C25 | 134 | Matched-Q grid/audit/treatments |
| C26 | 24 | Small-model BGD/FOO/VBS/SGD/Adam |
| C27 | 200 | Independent adaptation references |
| C28 | 24 | Independent B/K calibration cohorts |
| C29 | 16 | Fixed sampled-backward budget |
| **Total** | **1094** | Includes optional heldout rows |

Updates: 22539200; planned sampled BGD/point/FOO backwards: 211784000; VBS jobs use a separate compute accounting. 10 exact main-run aliases. 45 independent target protocols.

Run `bash scripts/run_drift_followup.sh --device cuda --data-root /path/to/data` for validation; add `--include-heldout` only after freezing the design, with no selection using test results. Heldout rows are exploratory. Failed competence, calibration, or matching gates block dependent jobs; inspect all failures. Independent matched-Q calibration fits five strengths per method and rate; audit uses separate seed and 15% tolerance, no post-audit retuning. Match is empirical, never exact by assertion. Batch-pure composition uses mirrored draws within transitions to preserve exact total exposures; instantaneous realized rate differs from nominal ramp. Small-model external comparisons share the model and stream but compute differs. Independent stationary target scoring is evaluator-only and does not influence training. Existing calibration safeguards for the original multi-seed confirmatory pipeline remain unchanged.

## Remaining limitations / not executable as part of this ledger

- Faithful MESU / exact Li et al. implementation and verification are not available in this runner; neural VBS is an explicitly experimental comparator, not a source-author reproduction.
- Historical auxiliary checkpoint probes, exact historical host/profile and archive reconciliation require original artifacts and host access; no fake training rows.
- Original confirmatory inference, multi-seed calibration confidence, and publication-level statistics cannot be satisfied with one seed. Original frozen confirmatory protocol is unchanged.
- CIFAR competence and matched-Q are conditional; failures block dependent runs; no silent retuning.
- Exact equal-wallclock matching and active external alarm-detector treatments remain unimplemented. Passive Page-Hinkley/ADWIN/Bayesian predictive reset comparison is integrated.

No hardware runs or successful test execution are claimed by this commit. Preflight and tests must pass before execution. See prior revision for audit history and original rationale.

## Additional integrity fixes

Cross-benchmark C11/C12 and additional Gaussian/rotation conditions use a common 20,000 updates; the prior ledger incorrectly mixed 8,000/20,000 and some Gaussian R3200 rows were infeasible. Small-model comparisons use 6,000 updates. C28 calibrates each changed B/K configuration independently. C29 fixes the sampled backward count at 200,000 for each comparison (not identical sample exposure or FLOPs). Passive analysis runs after training, or separately with `--phase passive`. See manifest `analysis_tasks` for unexecuted archive work and blocked faithful comparator obligations.

Gaussian methods and stationary references share the same independent diagonal BGD backend, consistent with existing Gaussian calibration. Duplicate identical Gaussian scale-two main jobs reuse aliases instead of retraining. Heldout execution is explicit opt-in and also requires passed independent original-protocol passive and closed-loop stationary validation. Failure blocks dependent rows; no threshold retuning on heldout data.

Power-ramp conditions use p=4 as specified by the proposal. The campaign report retains available detection, posterior, exposure, recurrence, recovery and compute diagnostics from verified training summaries.
