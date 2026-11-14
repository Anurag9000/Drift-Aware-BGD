# Frozen full-trajectory environment evidence and exact RQ1 factorial coverage

The model learner must never see environmental source labels, transitions
or true drift-rate trajectories. The evaluator and experiment planner,
however, MUST verify the intended schedule before confirmatory GPU jobs.

## 1. Freeze the complete nominal schedule

```bash
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/proposal.jsonl --expected-jobs 300

python -m drift_aware_bgd freeze-schedules \
  --plan-path results/plans/proposal.jsonl \
  --expected-jobs 300 \
  --output results/schedules/proposal_nominal.json

python -m drift_aware_bgd verify-schedules \
  --plan-path results/plans/proposal.jsonl \
  --receipt results/schedules/proposal_nominal.json \
  --expected-jobs 300
```

The schedule freezer hashes the exact one-based sequence of EVERY
planned minibatch, including nominal source indices, planned class
mixing proportions, transition labels and weights, true latent-source
TV-rate proxy (or angular-rate proxy), and exact Gaussian joint-TV
annotation where available. It separately records environmental
event boundaries, total source exposure, stable/transition steps
and total/maximum nominal rate.

Because trained **methods and training seeds do not change the nominal
schedule**, the freezer deduplicates identical complete environment
settings into one hash and indexes every original plan row assigned
to that hash. This conserves CPU preflight work for the 300-job primary
matrix. A source/plan change, missing source, unequal paired method
trajectory, corrupted receipt or missing job is rejected.

The historical 2019 multinomial schedule is explicitly different:
its source exposure counts are *expected categorical probabilities*,
not the deterministic dominant-source `StepPlan` visualization.
The freezer correctly hashes its complete mixture-probability series
without claiming that stochastic realized samples equal expected counts.

The resulting JSON is **evaluator-only**. No rate, source ID or
schedule truth is fed to training, the online detector or the
process-noise gate. It does not run models, download data or use a GPU.

For GPU execution:

```bash
python -m drift_aware_bgd dispatch-parallel \
  --plan-path results/plans/proposal.jsonl \
  --dataset-receipt results/provenance/datasets_proposal.json \
  --schedule-receipt results/schedules/proposal_nominal.json \
  --data-root data --device cuda --gpu-ids 0,1 \
  --expected-jobs 300 --eval-split test \
  --output results/dispatch/proposal_primary
```

Both optional proofs are verified before subprocess creation.
`scripts/run_source_first_pipeline.sh primary` now prepares and
verifies them automatically when `PARALLEL_GPU_IDS` is set.

## 2. Audit exactly all primary factorial cells

A 300-job total alone is insufficient: one rate/severity cell might
be omitted while another was accidentally duplicated. The independent
factorial auditor checks the **complete set** of expected cells.

```bash
python -m drift_aware_bgd audit-factorial \
  --plan-path results/plans/proposal.jsonl \
  --rates 0,50,200,800,3200 \
  --severities mild,medium,strong \
  --seeds 41,42,43,44,45 \
  --methods none,proposal_constant,proposal_global,proposal_selective \
  --output results/factorial/proposal_300_primary.json \
  --reuse-if-valid
```

The 5 x 3 x 5 x 4 grid is checked **cell by cell**. All methods in
one seed/rate/severity cell must use the identical paired sample/transform
RNGs. The primary mode additionally enforces the original author BGD
backend, original 200-200 MLP with Xavier initialization, proposal
CUSUM detector and exposure-balanced schedules. Across cells, the
normalized source/model/detector protocol must be identical apart
from the predeclared rate, severity, seed and method factors.

The CLI writes a create-only audit report even on missing-cell failure
and exits unsuccessfully. `--reuse-if-valid` allows an existing report
only when its complete normalized JSON and source fingerprint still
match the current frozen plan.

For an **exploratory** custom factorial, supply its own explicitly
defined factor arrays and `--allow-exploratory-model`. If a deliberately
non-balanced protocol is under study, additionally use
`--allow-unbalanced-schedule` and do not pool with the balanced primary
matrix. These switches are not appropriate for the frozen proposal
confirmatory primary.

## Separate scientific gates

The source-first primary pipeline now checks:

1. Original BGD/FOO-VB/VBS source integrity and unit/smoke suites.
2. CUSUM validation calibration plus independent passive and closed-loop audits.
3. Injected-process-Q budget from held-out validation runs.
4. Exact 300-cell primary factorial and declared sign-flip test family.
5. Unique source datasets, independent sample hashes and full nominal schedules.
6. Each worker's completed artifacts, independently validated by the
   GPU dispatch parent before the job is declared successful.

None of these gates substitutes for **executing GPU experiments**.
Passing source/plan checks is not empirical evidence of accuracy,
forgetting reduction, statistical significance or publication novelty.
