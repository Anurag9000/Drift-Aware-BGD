# Drift-Aware-BGD

An implementation-oriented research framework for task-agnostic Bayesian continual learning under controlled distribution drift. Includes the original Bayesian Gradient Descent (BGD) equation structure, a proposed **Volatility-Gated BGD (VG-BGD)** extension, deterministic exposure-balanced streams, prequential evaluation, task-free detection, atomic checkpoints, and experiment planning.

**Scientific status:** source implemented for the core BGD/VG-BGD pipeline; full MNIST/CUDA research sweeps and published-original reproduction are **not** claimed complete. A matrix-variate FOO-VB optimizer and a per-minibatch neural adaptation of variational beam search are implemented; neither is a reproduction of the original published experiments (see the FOO-VB and VBS reference audits). The proposed adaptation is a hypothesis, not an established improvement.

## Installation

~~~bash
git clone https://github.com/Anurag9000/Drift-Aware-BGD.git
cd Drift-Aware-BGD
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,plot]"
python -m pytest -q
~~~

PyTorch runs on CUDA if available; pass --device cuda to require a GPU explicitly.

## Fast smoke test (no data download)

~~~bash
python -m drift_aware_bgd smoke --output results/smoke
python -m drift_aware_bgd validate results/smoke
~~~

## Download MNIST, train baseline and proposed algorithm

~~~bash
python -m drift_aware_bgd download --config configs/reference.json
python -m drift_aware_bgd run --config configs/reference.json --method none --transition 0 --output results/bgd_abrupt
python -m drift_aware_bgd run --config configs/reference.json --method selective --transition 200 --output results/vg_gradual
python -m drift_aware_bgd validate results/vg_gradual
~~~

The official MNIST training set is stratified into 55,000 online training and 5,000 validation examples; the 10,000 official test images are reserved for independent evaluation.

## Resume a partial experiment

~~~bash
python -m drift_aware_bgd run --config configs/reference.json --method selective --transition 200 --output results/partial --stop-after 1000
python -m drift_aware_bgd run --config configs/reference.json --method selective --transition 200 --output results/partial --resume
~~~

## Plan and run a limited scientific matrix

~~~bash
python -m drift_aware_bgd plan --config configs/reference.json --stage pilot --seeds 901 --output results/pilot --plan-path results/plans/pilot.jsonl
python -m drift_aware_bgd run-plan --plan-path results/plans/pilot.jsonl --limit 1
python -m drift_aware_bgd aggregate --plan-path results/plans/pilot.jsonl --output results/aggregated
python -m drift_aware_bgd plots --csv results/aggregated/all_validated_runs.csv --output results/plots
~~~

The main implemented matrix contains 3 severities x 5 transition durations x 5 seeds x 4 BGD/diffusion methods = **300 jobs**. The previously proposed 375-job comparison additionally includes FOO-VB, which is not part of this planned matrix. Planning does not execute jobs.

## Design contracts

- The learner sees only image tensors and supervised labels. No source domain ID, task ID, boundary, true drift rate or mixture weight is passed to a non-oracle model.
- All primary domains share ten output classes, without new task heads or label-trick routing.
- Prequential predictions are computed before learning from each labeled minibatch.
- BGD accumulates gradients of the **summed** minibatch likelihood, matching the original optimizer convention.
- The controlled finite schedules allocate exactly equal input-example presentations to each domain.
- The proposed posterior predictive-prior diffusion can be disabled to reduce to ordinary BGD.
- A separate oracle mode uses environment truth and is explicitly **not task-agnostic**.
- Test accuracy does not control learning or detector thresholds.
- The scientific validator checks complete traces, exact counts, model outputs and method provenance; process exit alone is not certification.

## Source map

- src/drift_aware_bgd/optim.py: Gaussian posterior, MC BGD updates, bounded selective diffusion.
- src/drift_aware_bgd/schedule.py: exact balanced task-mixture schedules.
- src/drift_aware_bgd/data.py: MNIST domains, paired seeded source queues, hidden provenance isolation.
- src/drift_aware_bgd/detector.py: surprise, multi-timescale volatility, hysteresis, gradient-history ablation.
- src/drift_aware_bgd/passive_detectors.py: Page-Hinkley, River ADWIN adapter, offline detector scoring.
- src/drift_aware_bgd/training.py: end-to-end training, evaluation, RNGs, checkpoints, resume.
- src/drift_aware_bgd/metrics.py: forgetting, retention, BWT, prequential calibration and detection.
- src/drift_aware_bgd/experiments.py: planned jobs, fail-closed validation, aggregates.
- src/drift_aware_bgd/cli.py: all user-facing commands.

## References

- Zeno et al. (2018): https://arxiv.org/abs/1803.10123
- Official BGD code: https://github.com/igolan/bgd
- Zeno et al. (2021), FOO-VB: https://arxiv.org/abs/2010.00373
- Li et al. (NeurIPS 2021), irregular Bayesian distribution shifts.

See docs/SCIENTIFIC_PROTOCOL.md and docs/COMPLETION_LEDGER.md for detailed research scope and honest completion status.

## Expanded offline verification and experiments

Run the synthetic integration suite without MNIST downloads:

~~~bash
python scripts/smoke_suite.py --output results/integration_smoke
python -m pytest -q
~~~

Stationary chunking negative control:

~~~bash
python -m drift_aware_bgd run --config configs/reference.json --dataset synthetic --scenario stationary_chunks --steps 100 --chunk-steps 10 --transition 0 --batch-size 8 --eval-every 20 --checkpoint-every 20 --method selective --output results/stationary_chunks
python -m drift_aware_bgd validate results/stationary_chunks
~~~

Continuous rotation synthetic test:

~~~bash
python -m drift_aware_bgd run --config configs/reference.json --dataset synthetic_rotation --scenario trajectory --steps 100 --transition 10 --batch-size 8 --eval-every 20 --checkpoint-every 20 --method rate_selective --output results/rotation_smoke
~~~

Independent evaluation-only reference targets (validation split):

~~~bash
python -m drift_aware_bgd calibrate-adaptation --config configs/reference.json --reference-steps 4000 --targets-output results/reference_targets.json
python -m drift_aware_bgd run --config configs/reference.json --method selective --transition 200 --adaptation-targets results/reference_targets.json --output results/with_adaptation_targets
~~~

Reference targets must match transformation configurations; the program rejects mismatches. The main plan generates 300 jobs, and additional rate-policy, Monte Carlo, fixed-exposure batch-size, classical optimizer and stress registries are available.

GitHub Actions has not provided a usable executed-test trace. Do not interpret the presence of test code or a CI workflow as proof of correctness or completed GPU experiments.

## Source-authoritative original BGD and proposal-exact VG-BGD

All 23 non-metadata original files are preserved with identical Git blob SHAs under `upstream/bgd_original/` (pinned upstream commit `275cab5dfd653d45863ba86fd547dec8d3e4f272`). The original optimizer is selectable through `bgd.backend = "original"` or `--bgd-backend original`; historical runs retain the independent default. The proposed diffusion variants are `proposal_constant`, `proposal_global` and `proposal_selective`, distinct from existing exploratory methods. The three-evidence detector requires a stationary frozen calibration file; use the diagnostic-only reference configuration followed by `calibrate-cusum`. See `docs/MIGRATION_AND_PARITY.md` and `docs/ORIGINAL_FIRST_RUNBOOK.md`.

**New planning stages:** `--stage proposal_pilot` creates the 3-duration × 4-method one-seed validation pilot; `--stage proposal` creates the 3-severity × 5-duration × 4-method × 5-seed source-original proposal grid (300 planned jobs with five seeds). Both require a frozen CUSUM calibration and `bgd.backend=original`. Neither stage launches jobs when only `plan` is invoked. See the original-first runbook before scientific use.

### Frozen process-variance budget for confirmatory comparisons

The proposal-exact constant-diffusion control is now calibrated against **actual mean injected process variance** from independent validation runs, not merely mean CUSUM volatility. Use `calibrate-proposal-constant` to obtain a frozen artifact, then supply `--constant-budget` to the `plan` or `run` command. The `proposal` stage refuses uncalibrated budgets; `proposal_pilot` remains exploratory. See `docs/CONSTANT_PROCESS_NOISE_BUDGET.md`.

## Experimental full-matrix FOO-VB training baseline

The authors' matrix-normal FOO-VB equations and modern fixed-point solver are available through `--optimizer foo_vb` with configurable `--foo-alpha`, `--foo-eta`, `--mc-samples`, and `--prediction-samples`. FOO-VB uses the same supervised task-agnostic data streams, prequential evaluation, checkpoint/resume and scientific validator, but **retains a separate full matrix-normal posterior** and does not use BGD/VG-BGD uncertainty diffusion or the proposal CUSUM calibration. Its identity is recorded as `matrix_foo_vb`.

Run a small CPU integration smoke via `bash scripts/run_foo_vb_validation.sh smoke`. An intentionally limited 200-step validation-only MNIST pilot is available via `DEVICE=cuda bash scripts/run_foo_vb_validation.sh pilot`. The 1025×1025 first-layer matrix factor requires costly dense linear algebra and substantial compute. The pilot is **not the published 28×28 FOO-VB reference, not a compute-matched BGD comparison, and not a validated baseline until actual tests and source-author trajectory parity pass**. It does not join the original 300-job VG-BGD confirmatory matrix automatically.

## Variational Beam Search reference (Li et al. 2021)

The pinned original source and license are preserved under `upstream/vbs_original`, with SHA verification through `python scripts/verify_vbs_integrity.py`. A separate source-oriented one-dimensional conjugate-Gaussian beam-search implementation is in `src/drift_aware_bgd/vbs_gaussian.py`. Run `python -m pytest -q tests/test_vbs_gaussian.py` to compare its hypotheses and scores against the authors' original toy implementation. **This is a toy model reference, not a working neural PyTorch VBS baseline, and VBS has not joined the confirmatory BGD/VG-BGD matrix.**

## Experimental online neural Variational Beam Search

A standalone, clearly distinguished source-aligned **PyTorch minibatch adaptation** implements neural VBS hypothesis branching, independent mean-field variational posteriors, jump/stay prior broadening, ELBO comparison, beam diversity, weighted predictions and full RNG/checkpoint state. It is NOT the original authors' task-chunked TensorFlow CNN study, nor a result in the 300-run BGD/VG-BGD confirmatory matrix. Commands: `python -m drift_aware_bgd vbs-neural --config configs/vbs_neural_synthetic_smoke.json --eval-split validation`, then `python -m drift_aware_bgd vbs-validate results/vbs_neural_synthetic_smoke`; or `bash scripts/run_vbs_neural.sh smoke`. The real-MNIST validation-only exploratory pilot is `DEVICE=cuda bash scripts/run_vbs_neural.sh pilot`. Published VBS neural reproduction and empirical method comparisons remain outstanding.

### Metric and calibration protocol note

Adaptation delay is censored at the next change and does not count pre-existing target competence as newly acquired. Seen-domain accuracy is separately reported from all-domain generalization. Validation rejects missing scheduled evaluation steps or incompatible summary metrics.

Legacy stationary EMA calibration is training-stream based despite a validation evaluation split; for confirmatory proposals use the separate frozen three-signal CUSUM calibration, passive and active stationary audits, and budget-matched variance controls.

## New focused research planning and integrity tools (source implementation)

The core BGD/VG-BGD equations and source-first primary 300-job matrix remain
unchanged. Additional **exploratory** environment protocols and planning
commands are implemented:

```bash
python -m drift_aware_bgd study-list
python -m drift_aware_bgd study-plan --study fixed_hold \
  --config configs/reference.json --seeds 901 \
  --plan-path results/plans/fixed_hold.jsonl
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/fixed_hold.jsonl --plan-only \
  --required-methods none,constant,uniform,selective \
  --expected-jobs 20 --expected-strata 5
```

Fixed-H and explicit custom visits intentionally do **not** have the equal
exposure contract of the primary balanced scheduler. See
[visit schedule documentation](docs/VISIT_SCHEDULES.md) and
[study planner documentation](docs/STUDY_PLANNER.md).

An analytically specified Gaussian **joint (X,Y)** classification benchmark
is also available with separately seeded data pools, exact population joint
KL/TV for its source translations, and a separate rate–magnitude planner:

```bash
python -m drift_aware_bgd study-plan --study gaussian_magnitude \
  --config configs/gaussian_reference.json --seeds 901 \
  --plan-path results/plans/gaussian_magnitude.jsonl
```

The normal training pipeline now stores dataset-content fingerprints and
checkpoint-attested trace prefixes; scientific artifact validation checks
full trace byte hashes. See [dataset provenance](docs/DATA_CONTENT_PROVENANCE.md)
and [trace recovery](docs/TRACE_CHECKPOINT_RECOVERY.md). Independent
held-out prediction replay for the main BGD trainer remains future work.

For the ordered backlog, consult
[the 181-step implementation tracker](docs/IMPLEMENTATION_TRACKING.md)
and run `python scripts/roadmap_status.py`. A status of
`coded_unverified` means source changes exist, **not** that full checkout,
GPU, published-paper reproduction, or scientific empirical tests passed.

### CIFAR-10 appearance-drift extension

The separate CIFAR experiment uses one shared 10-class output, deterministic
per-domain corruption transforms, a `small_cnn` backbone and a source-first
dataset split. See [CIFAR benchmark](docs/CIFAR_BENCHMARK.md). This is not
author-paper BGD reproduction. It has an offline synthetic-data integration
test and a 120-jobs-per-seed exploratory planner; no real CIFAR/CUDA
performance is claimed.

### Detector signal ablations

The primary three-signal CUSUM remains frozen. Seven evidence-subset policies
(surprise, KL, gradient, three pairwise combinations, and full) now have
independent source-original stationary calibration job planners. Use
`python -m drift_aware_bgd plan-detector-calibration --help` and
[detector ablation plans](docs/DETECTOR_ABLATION_PLANS.md).
Planning the source jobs does NOT mean thresholds have been fit or audits passed.

## Research implementation continuation (November 2026)

The primary source-first original-BGD/VG-BGD study is unchanged. These
*separate* research controls and source checks have been added:

```bash
# Plain BGD versus passive detection, matched model and environment seeds
python -m drift_aware_bgd plan-bgd-controls \
  --config configs/reference.json --seeds 901,902 \
  --plan-path results/plans/bgd_controls.jsonl

# Inspect paired detector completeness without executing jobs
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/bgd_controls.jsonl \
  --method-dimension detector \
  --required-methods bgd_plain,bgd_passive_ema \
  --expected-jobs 4 --expected-strata 2 --plan-only

# Validate schedule, exposure, evaluation and static state requirements
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/bgd_controls.jsonl --expected-jobs 4

# Independently replay the final held-out evaluation of a completed run
python -m drift_aware_bgd validate results/path_to_completed_run \
  --replay-heldout --data-root data

# Independent stationary source plans for persistent vs instantaneous CUSUM
python -m drift_aware_bgd plan-persistence-calibration \
  --config configs/proposal_stationary_calibration.json \
  --stage threshold --variants persistent,instantaneous \
  --plan-path results/plans/persistence_threshold.jsonl
```

Exploratory VG-BGD gate variants are documented in
[selective gate ablations](docs/SELECTIVE_GATE_ABLATIONS.md) and planned
through [gate studies](docs/GATE_STUDY_PLANNER.md). Explicit rotation
endpoint studies and their distinct angular-rate evaluator truth are
documented in [rotation magnitude](docs/ROTATION_MAGNITUDE.md) and
[continuous-rotation truth](docs/CONTINUOUS_ROTATION_TRUTH.md).

Preflight's parameter and FOO-VB covariance-factor estimates are **static
lower bounds**, not measured hardware memory usage:
[resource estimates](docs/RESOURCE_PREFLIGHT.md).

This repository distinguishes source implementation from numerical
verification, GPU execution and publishable scientific results. Current
GitHub Actions failures do not establish successful integration testing.
Track open requirements with `python scripts/roadmap_status.py`.

## Additional research controls and evidence closure

The research programme now has additional **source-level, unverified**
components:

- [Dependency-aware research stages](docs/RESEARCH_PIPELINE.md):
  explicit `pipeline-status` and `pipeline-run`, immutable transitive
  prerequisite receipts, and a mandatory full-suite diagnostic step
  before aggregation. Does not run anything in the background.
- [Frozen CUSUM policy treatment matrices](docs/DETECTOR_TREATMENT_MATRIX.md):
  detector-weight, KL-basis and temporal-persistence variants must be
  independently calibrated/audited before planned drift interventions.
- [Paired multiple-testing inference](docs/PAIRED_MULTITEST.md):
  exact sign-flip p-values, seed bootstrap CIs, Holm/FDR corrections.
- [Stationary noise controls](docs/STATIONARY_NOISE_CONTROL.md):
  time-stationary iid observation noise with private checkpointed RNG.
- [FOO-VB feasibility](docs/FOO_VB_FEASIBILITY.md):
  reject unsupported modules or oversized dense covariance factors
  before allocating matrices.
- [Stagewise run diagnostics](docs/STAGEWISE_DIAGNOSTICS.md):
  artifact, prediction, detector, diffusion, posterior and compute checks.
- [Bayesian change-point passive comparator](docs/BAYESIAN_CHANGEPOINT.md)
  and [validation-only passive alarm calibration](docs/PASSIVE_ALARM_CALIBRATION.md).
- [Runtime environment provenance](docs/RUNTIME_PROVENANCE.md):
  Python/wheels/CUDA/GPU identity bound into pipeline receipts.
- [Exact sign-flip feasibility and statistical power](docs/SIGNFLIP_RESOLUTION_AND_POWER.md):
  the five-seed original primary matrix cannot reach a two-sided exact
  p-value below 0.0625; run `signflip-resolution --paired-seeds 5 --hypotheses 30`
  before committing GPU time. Eleven paired seeds are the **minimum possible**
  for a first Holm rejection across the 30-hypothesis family, not a power guarantee.
  Jointly testing all three proposal interventions gives **90 hypotheses**
  and requires at least **12 paired seeds** for even one Holm rejection
  to be mathematically possible. Use `analyze-paired-multitest --treatments`
  to correct that full family rather than three separate p-value families.
- [Strict or draft research evidence bundles](docs/RESEARCH_EVIDENCE_BUNDLE.md):
  staged create-only publication, immutable artifact hashes, explicit
  readiness blockers, and `verify-research-bundle --bundle <directory>`
  for local content verification. Full external run artifacts require
  separate source-first validity checks.

A minimal implementation inspection is:

```bash
python -m pip install -e ".[test,plot]"
python -m compileall -q src tests scripts
python -m pytest -q
python scripts/roadmap_status.py
python -m drift_aware_bgd pipeline-status --root . --device cuda
```

**Source code and tests have been committed, but the full checkout tests
and hardware scientific experiments have not been verified during this
conversation.** No algorithmic superiority, paper reproduction or
publishable performance is claimed from source commits alone.

## Additional implementation: parallel execution and matched-Q science

The source tree now also includes these **code-level, not yet
hardware-verified** workflows:

- [Bounded parallel CPU/multi-GPU dispatch](docs/PARALLEL_GPU_DISPATCH.md)
  through `dispatch-parallel`. Every subprocess uses the existing
  source-validated `run-plan --job-index` training and resume path, and
  receives one explicitly isolated GPU (default one worker per GPU).
  The job plan is copied and SHA256-checked before dispatch.
- [Injected-Q amount matching](docs/GATE_Q_MATCHING.md) through
  `plan-gate-q`, `freeze-gate-q` and `audit-gate-q`.
  Original selective process noise is the anchor. Other gate strengths
  are chosen solely from paired validation runs and checked on disjoint
  reserved audit seeds; failed independent Q-budget audits refuse
  positive scientific claims.
- [BDG posterior plasticity and variance diagnostics](docs/POSTERIOR_VARIANCE_DIAGNOSTICS.md)
  through the original BGD posterior summary and `audit-variance`.
  The source code now reports `eta*sigma^2` effective mean-update
  coefficients, normalized uncertainty, Gaussian posterior entropy and
  independently checks optimizer cumulative Q against per-batch traces.

Example hardware-free exploration:

```bash
python scripts/roadmap_status.py --status coded_unverified
python -m drift_aware_bgd dispatch-parallel \
  --plan-path results/plans/proposal.jsonl --device cuda \
  --gpu-ids 0,1 --expected-jobs 300 --dry-run \
  --output results/dispatch_preview
```

The above dry-run is a *placement preview*, not a GPU run. Real
confirmatory training still requires frozen CUSUM/audit/Q sources,
the full 300-job plan, all dependencies and actual capable hardware.

## Further RQ1/RQ2 implementation and independent audit contracts

Additional committed source-level research tools:

- [Switch-frequency by transition-duration study](docs/SWITCH_FREQUENCY_STUDY.md):
  4 switch counts x 3 rates x default paired seeds/methods under one
  fixed horizon, with stable-dwell coupling declared, not concealed.
- [Detector threshold and onset-sensitivity curves](docs/DETECTOR_OPERATING_CURVES.md):
  causal post-hoc rising-edge alarms, event recall/delay and stationary
  false alarms, with explicit **no confirmatory-test threshold tuning**.
- [Evaluator-only example reuse and metric integrity](docs/EXPOSURE_METRIC_INTEGRITY.md):
  sample-id/domain-id unique/repeat counts, checkpoint recovery,
  source-trace conservation, and independent metric recalculation.
- [Seed-random-intercept hierarchical RQ1 analysis](docs/HIERARCHICAL_RQ1.md):
  full factorial log(1+R) x method x severity, no missing jobs,
  convergence checks and Holm/BH family correction.

Hardware-free source-check commands remain:

```bash
python -m compileall -q src tests scripts
python -m pytest -q
python scripts/roadmap_status.py
```

**Scientific status:** All new research blocks are recorded as
`coded_unverified` until the complete checkout tests and the relevant
source/dataset/GPU experiments actually pass. GitHub Actions currently
reports failures with no usable Python test-step logs exposed by its
job-log API. Source commits are not measured performance results.

## Source-first dataset and checkpoint evidence closure

The repository now has further source-committed, **not checkout-verified**
contracts:

- [Repeated-step pinned original BGD numerical parity and atomic
  posterior checkpoint validation](docs/BGD_SEQUENTIAL_PARITY.md),
  via `python -m drift_aware_bgd audit-bgd-parity`.
- [Plan-specific, deduplicated raw dataset preparation and content
  fingerprints](docs/DATASET_PREPARATION.md),
  via `prepare-plan-data` and `verify-plan-data`.
- [Bounded parallel GPU dispatch with independent parent-side result
  validation](docs/PARALLEL_GPU_DISPATCH.md), optionally requiring a
  source-plan-data preparation receipt. Workers never download datasets
  simultaneously.
- Immutable scientific plan writing: same bytes can be reused, but a
  changed model/seed/calibration/output plan cannot overwrite the
  original experiment manifest path.
- Final BGD/FOO checkpoint SHA256/size attestation in both
  `manifest.json` and `summary.json`; the completed-run validator
  independently streams the final checkpoint bytes to reject missing,
  changed or truncated artifacts.
- [CI runner diagnostics and runnable CPU acceptance commands](docs/CI_RUNNER_DIAGNOSTICS.md).
  Current Actions failures have no exposed test-step records and
  cannot be interpreted as Python test failures or successes.

The 181-step ledger distinguishes committed code from successful unit
tests and actual trained benchmark evidence. Source commits are not
scientific results or a completed historical author reproduction.

## New source-level RQ1/RQ4 safeguards (2026-11-14)

The newest implementation increment adds:

- [Full nominal environment schedule evidence](docs/FROZEN_ENVIRONMENT_COVERAGE.md):
  exact per-minibatch source-mixture/transition/rate hashes,
  deduplicated across paired methods and seeds, freeze/verify commands,
  and optional `--schedule-receipt` enforcement at GPU dispatch.
- [Predeclared primary factorial audit](docs/FROZEN_ENVIRONMENT_COVERAGE.md):
  verifies every one of the 300 expected R × severity × seed × method
  cells (not merely a matching total job count), and rejects modified
  source/model/detector/RNG protocol.
- [Transient damage and recovery experiments](docs/TRANSIENT_RECOVERY_STUDY.md):
  18 rate × pulse-length × severity environmental conditions, separate
  pre-return competence from new post-return recovery, and preserve
  censored/unobserved outcomes in scientifically audited summaries.
- The source-first primary launcher now automatically freezes and
  verifies schedule receipts and audits exact factorial completeness
  before bounded GPU training.

```bash
python -m drift_aware_bgd freeze-schedules \
  --plan-path results/plans/proposal.jsonl --expected-jobs 300 \
  --output results/schedules/proposal_nominal.json
python -m drift_aware_bgd audit-factorial \
  --plan-path results/plans/proposal.jsonl \
  --output results/factorial/proposal_300_primary.json \
  --reuse-if-valid
```

All new source components have accompanying tests and are committed
to `main`, but still require full-checkout execution verification.
GitHub Actions reports immediate failures without executed-step
evidence exposed to this session. No GPU-derived research results
are claimed by these commits.

## Continued algorithm research and requirement audits (November 2026)

Recent source-level additions on `main` include:

- [Repeated pulse recurrence](docs/MULTI_PULSE_RECOVERY.md):
  event-separated A-B-A-B-A / A-B-A-C-A return dynamics, no borrowing
  future recovery credit, 192-job exploratory planning.
- [Five pinned-author BGD prediction rules](docs/HISTORICAL_INFERENCE.md):
  MAP, test-MC per-draw accuracy, committee voting, averaged-softmax
  prediction and init-std sampling, evaluated separately on a
  verified historical source-BGD checkpoint.
- [Causal temporal VG-BGD Q-gating](docs/TEMPORAL_Q_ABLATIONS.md):
  identity, EMA, exact delay, hysteresis and finite burst modes;
  checkpointed state, replayable source-only Q trace and 30-job
  validation-only experimental planning. Original source equations
  remain unchanged.
- [Full requirement-to-evidence traceability](docs/IMPLEMENTATION_TRACKING.md):
  `research/requirement_traceability.json` and
  `audit-requirements` identify source, test and document candidates
  for all 181 roadmap steps. Missing mappings remain explicit, and
  strict audit refuses incomplete implementation/verification.
- [Future-information isolation tests](tests/test_causal_isolation_contracts.py):
  detector future-invariance, lagged posterior evidence, RNG
  checkpoint replay and learner/evaluator metadata separation.

```bash
python -m drift_aware_bgd audit-requirements \
 --root . --output results/requirement_audit/current.json \
 --reuse-if-valid

python -m pytest -q \
 tests/test_multi_excursion_recovery.py \
 tests/test_historical_inference.py \
 tests/test_causal_isolation_contracts.py \
 tests/test_requirement_audit.py \
 tests/test_temporal_gate.py
```

All of these source modules are committed but NOT considered
whole-checkout or hardware verified until commands actually execute
successfully on the pinned revision. Research effects, source-paper
accuracy reproduction, independent detector/Q calibration and GPU
confirmatory matrices remain unverified.
