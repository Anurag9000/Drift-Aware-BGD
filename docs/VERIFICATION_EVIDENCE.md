# Verification evidence: original-source BGD, 2026-11-11

## Exact original-source identity

- Authors' pinned original optimizer: `igolan/bgd` commit `275cab5dfd653d45863ba86fd547dec8d3e4f272`.
- Original `optimizers_lib/bgd_optimizer.py` Git blob SHA: `35c83810d6a29abd9cf987e387ead5920981ef98`.
- The complete vendored snapshot includes 23 non-metadata blobs with matching source Git IDs; four `.DS_Store` Finder metadata files are excluded.
- Original optimizer used for the isolated CPU numerical tests was checked to have precisely the same Git blob SHA before test execution.

## Actually executed local verification

- Execution context: standalone local reconstruction of the relevant source adapters, config, models and training-step helper, **not** a full clone of the GitHub research repository.
- CPU software: Python 3.13.5, PyTorch 2.10.0+cpu, pytest 9.0.2.
- Command: `PYTHONPATH=/mnt/data/bgd_validation/src python -m pytest -q /mnt/data/bgd_validation/tests`.
- Result: **12 passed in 2.01 seconds**.
- Scope: fixed-perturbation optimizer mean/STD parity across multiple steps/batch sizes, paired training-step parity, optimizer checkpoint/resume and selected diffusion/detector numerical tests.
- The local independently implemented optimizer and testing environment are reconstructed comparison components; their tests do not establish compatibility for the complete updated GitHub checkout.

## Explicitly not verified

- GitHub repository complete pytest and synthetic integration smoke suites.
- The newly added threshold fitter, variance-budget calibration and source-first shell pipeline on a fully checked-out repository.
- CUDA computation, real-MNIST execution, historical 2019 result reproduction, the planned 300-job study, and FOO-VB / irregular-shift baselines.
- Published scientific performance advantage, rate interaction or uncertainty-calibration improvements.

## CI status

- GitHub Actions latest source commit reported a failed `tests` job, but the available GitHub app response exposed no executed job steps or test logs. Failure cause is undetermined, **not** evidence of a passing or failing Python assertion.
- The repository's `scripts/run_source_first_pipeline.sh verify` is the acceptance gate to run on a real checkout. Do not advance to scientific reports until it executes successfully.

## Required next acceptance checks

1. Run all source-integrity tests and full pytest from the same source checkout.
2. Run synthetic integration and source-original versus independent BGD paired trajectories.
3. Run stationary calibrations on independent validation seeds and certify the frozen source fingerprint.
4. Run an original-source held-out pilot, diagnose posterior/detector traces stage by stage.
5. Run historical reference and only then scientific 41–45 multi-seed matrix when acceptance criteria pass.

## Additional code-only work after original optimizer CPU parity

The FOO-VB matrix numerical primitives, standalone optimizer, author-contraction parity tests, fixed-point residual tests and resume tests were added **after** the earlier 12/12 isolated BGD CPU pass. That earlier test pass gives no execution evidence about FOO-VB. The full GitHub repository's Actions runs continue to report failure without accessible executed steps/logs. Do not interpret these new test definitions as executed, nor treat preserved FOO-VB source as benchmark parity.

## Isolated CPU BGD retest and latest scientific checks

On 2026-11-11, reran `PYTHONPATH=src python -m pytest -q tests` within the pre-existing isolated `/mnt/data/bgd_validation` harness (partial reconstruction, not the full GitHub checkout). Result: 12 passed in 1.84s (torch 2.10.0+cpu, Python 3.13.5). This verifies only its original-BGD/core numerical tests. The new three-holdout CUSUM fitter, independent audit, occupancy criterion, three-seed Q-budget fitter and full GitHub checkout have not been executed in this environment. Recent GitHub Actions jobs have failed after about three seconds with no executed job steps or downloadable test logs; their failure cause is not established by test evidence.

## New unexecuted validation gates and resume checks (2026-11-12)

The active VG-BGD closed-loop stationary audit (seeds 9720/9721), reachable process-variance normalization, third frozen evidence SHA, six source/trace-integrity regression categories, and idempotent `ensure-run` command have been committed to GitHub main. The full checkout is unavailable in the container due to GitHub DNS restrictions; the GitHub Actions runner still reports failure with no executed job steps. Those tests are **defined, not executed**. None of these commits proves false-alarm control, model accuracy, a FOO-VB result, or a successful multi-seed research run.

## GitHub Actions runner limitation, latest observation

Run https://github.com/Anurag9000/Drift-Aware-BGD/actions/runs/43085459151 (commit c228318fd9ad0376f690123f040bf2f25ceee26e) completed as failure approximately three seconds after triggering. The GitHub jobs endpoint showed an empty steps array. Attempt to retrieve job 130748531580 logs returned an upstream 404 BlobNotFound. Therefore no Python traceback or actual test assertions are available. **Do not infer failed unit tests or successful regression execution from these statuses.** A full checkout on a functioning runner remains the acceptance requirement.

## Isolated immutable-artifact helper execution

On 2026-11-12, the current `frozen_artifacts.py` implementation was copied verbatim into a temporary isolated Python 3.13 environment and tested using pytest 9.0.2. Results before the atomic-publication extension: **5 passed in 0.06s** (creation, byte-identical reuse, mismatch rejection, opt-in enforcement and missing regenerated document), plus py_compile success. This does **not** represent a whole-checkout or GitHub CI pass. Additional atomic-initial-publication failure tests are now coded; a separate local rerun is required before claiming those tests passed.

## Isolated crash-safe evidence publication execution (2026-11-12)

After the atomic `os.link` publication improvement, the self-contained `frozen_artifacts.py` implementation was separately copied into the local Python 3.13 runtime and exercised using pytest 9.0.2. Results: **7 passed in 0.05 s**, with py_compile successful. The cases tested creation, byte-identical reuse, changed-provenance refusal, refusal without opt-in, missing temporary document, interrupted producer leaving NO partial permanent artifact, and missing initial candidate. This is isolated code-level evidence only; full GitHub checkout and all other experiment tests remain unexecuted here.

## Li et al. (2021) VBS original blob identity — Git tree verification

Selected VBS source archive: pinned `mandt-lab/variational-beam-search` main commit `e48456d852b51594a053ae5d7ed59684cb0f8eaf`. The 17 selected source files were copied into `upstream/vbs_original`. After committing, compared every resulting Git tree blob SHA with the corresponding original pinned upstream tree: **17/17 Git blob identities matched** (GitHub connector source inspection, not local pytest). Added the VBS integrity verifier to source-first preflight and GitHub CI. This does not imply any PyTorch VBS model runs or success of CI test steps.

## Isolated neural VBS PyTorch CPU verification (2026-11-12)

A temporary local checkout of the **exact** GitHub implementation blobs for `vbs_beam.py` and `vbs_neural.py` was reconstructed from the connected repository source. Local `git hash-object` identities matched GitHub's own blob hashes: `vbs_beam.py` = `4ab59e0e2b78d216eb130b70a84d94b5495ecd59`; `vbs_neural.py` (after detailed ELBO audit tracing) = `4efe795e1b9bb4d88ca27f73a7f087e48ca02f3f`. Both tested with Python 3.13, PyTorch 2.10 CPU, NumPy and SciPy installed.

Isolated execution PASSED: (i) neural posterior MC updating, hypothesis branching, beam pruning and finite prequential loss for three updates; (ii) complete posterior/RNG checkpoint restore and exact subsequent parameter/score trajectory over four sequential updates; (iii) held-out evaluation MC randomness does not alter later learning; (iv) the source no-broadening VCL-style one-hypothesis path for four updates; (v) original-style bounded three-decision suffix and exact restore over seven steps; (vi) split online/evaluation predictive forward counters; (vii) tampered saved compute counts rejected without mutating state; (viii) independent reference reproduction of original `real_data/vbs.py` beam pruning agreed over **1,080 randomized candidate configurations**; (ix) original ELBO Bernoulli scoring agreed over **50 randomized examples**; (x) logged parent evidence, candidate ELBO scores, selected beam indices, decisions and change probability recomputed exactly for seven online minibatches.

**Boundaries:** These tests executed only the two named exact-source modules in a temporary CPU environment, plus a manually transcribed independent reference implementation of the authors' beam selection equations. The local environment cannot clone the complete GitHub repository due DNS restrictions. The full `vbs_experiment.py` runner, its on-disk trace/JSON/manifest validator, the 40-step MNIST pilot, native GPU operation and original TF1 neural VBS reproduction remain **UNVERIFIED**. GitHub Actions run `43156787556` failed with zero visible steps; no unit-test failure or passing suite can be inferred from that result. Later stagewise audit code in `vbs_experiment.py` was committed but was not part of these isolated core executions.

## Isolated neural VBS artifact-integrity tests (2026-11-12)

The standalone `vbs_artifact_integrity.py` module and corresponding tests were authored locally under `/mnt/data/vbs_checkout` in Python 3.13, PyTorch 2.10 CPU and pytest 9.0.2. **10 passed in 1.25 seconds**, plus `py_compile` success. Tests cover exact dataset content/split/dtype fingerprints, global RNG invariance, committed JSONL order and byte attestation, corrupted records, half-written uncommitted crash suffix, and atomic temporary-file cleanup. These results apply only to this standalone module, not the complete disk-backed neural VBS runner or MNIST experiments.

## Independent VBS final-artifact consistency audit (2026-11-12)

Added `vbs_result_audit.py`, tested in an isolated Python 3.13/pytest 9.0.2 environment: **9/9 tests passed**, before direct source commit. The module cross-checks final checkpoint hypothesis scores and decision histories against the last prequential record, summary beam/cursor, Bayesian change probability, trace-average NLL, domain-ordered finite held-out metrics, equal evaluation-domain sample counts, and the exact held-out MC forward count derived from beam size, examples, predict-MC and 128-sample evaluator batch. These do not independently reproduce predictive accuracy against the original images; source data replay and whole-checkout integration remain outstanding.

## Replayed final heldout predictions (new, unverified integration)

Added an opt-in `--replay-heldout` validation path requiring exact original dataset content, original resolved CPU/CUDA device, saved pre-evaluation MC RNG and final variational beam. Recomputed domain accuracy/NLL must match saved reported metrics; final evaluation RNG must match the post-evaluation checkpoint. This check avoids trusting plausible-looking, self-consistent JSON alone. `compare_replayed_heldout_metrics` also passed one additional isolated numerical regression (10/10 total standalone audit tests), but the full disk-backed predictor-replay integration and real MNIST/CUDA re-evaluation are **not yet executed**.

## Source-exact final-state audit re-verification

The GitHub blobs `ef77bfe3df0c945419ccd72965980be7674d2e2d` (`vbs_result_audit.py`) and `186227cfcfae1e49e0cdfec5bb041bb83de1e542` (`tests/test_vbs_result_audit.py`) were matched against local `git hash-object` output and run through isolated Python 3.13 pytest 9.0.2: **10 passed in 0.04 s**. The additional tenth test independently verifies that a plausible heldout accuracy/NLL mutation is detected when compared with replayed predictions. The optional full predictor replay mode is coded and the run scripts call it, but it has not been executed in a complete checkout.

## Post-audit P0 corrections and isolated verification (2026-11-13)

Source-level commits on main correct passive detector scenario scoring and causal gradient replay; censored adaptation windows; first-acquisition retention; missing scheduled evaluator snapshots; finite metric/summary integrity; old EMA calibration provenance; and source-revision-bound adaptation references.

Execution scope: this container cannot clone GitHub due DNS restrictions. Isolated Python 3.13/pytest 9/torch 2.10 CPU checks passed 3/3 tests on a direct transcription of the updated adaptation logic and 4/4 tests on a verbatim copy of evaluation_schedule.py. Total: 7 isolated tests PASS. These are NOT whole-checkout pytest, real-data scientific experiments, or CUDA verification.

GitHub Actions continues reporting failure without usable executed step logs. The problem's cause remains unverified. Full repository pytest, dataset-pipeline runs, confirmatory calibration, original source reproduction and the scientific 300-run matrix remain unverified.

## Evaluator-target identity and immutable-reference patch verification (2026-11-13)

- `evaluation_targets.py` is a standalone evaluator-only canonicalization/fingerprinting module. Its local validation copy was verified to match GitHub blob SHA `70e080f4cb1124dbf5b6bff2a65340761460976e` exactly using `git hash-object`.
- `frozen_artifacts.py` was likewise reproduced byte-for-byte with verified Git blob SHA `f1def45864adc9790ae9c2e6dd23d2b62c728993`.
- Python 3.13 / pytest 9 executed isolated regression checks on these exact modules: **19/19 passed**. Checks covered target sorting, hash determinism, roundtrip validation, NaN/infinity/out-of-bounds target refusal, malformed domain keys, atomic publication, no-clobber, interrupted publication and byte-identical revalidation.
- A separate exact-source `evaluation_schedule.py` isolated test run passed **4/4** and matched its Git blob `773f6c8ef11e10ec9bfafe5f79feaab116d6fab7`.
- `train_run` now freezes evaluator-only target values/sha256 in the manifest, checkpoint and final summary, rejects changed targets on resume, and `validate_run` reconstructs reported adaptation scores. This *integrated* path is **coded but not whole-checkout verified**.
- The complete scientific validator additionally reconstructs hidden drift-rate proxy annotations, detection/recurrence/rate-tracking scores and final retention from actual artifacts. These integrated checks are also **coded, not executed as whole-repository pytest**.
- Exploratory `run`/`ensure-run` defaults were changed to validation. Explicit test-split runs remain possible for controlled confirmatory and historical reference protocols.

**Important evidence boundary:** these exact-source isolated module tests do not constitute the entire repository's pytest, actual MNIST scientific results, CUDA execution, or validated improvement of proposed VG-BGD over original BGD. GitHub Actions continues to fail without executed-step logs; runner/environment cause remains unconfirmed.

## Exact-source clustered adaptation bootstrap verification (2026-11-14)

To avoid treating authored tests as executed evidence, three exact files from the latest GitHub main were re-created byte-for-byte in an isolated Python 3.13.5 / pytest 9.0.2 CPU workspace and verified using `git hash-object` against the GitHub blob SHA:

- `src/drift_aware_bgd/adaptation_survival.py`: `6e7a48549612e30ed5c1108255b1000758d2f0c2`
- `src/drift_aware_bgd/adaptation_cluster_bootstrap.py`: `8d338afe86290ac61b1c362de068cf79521d2fee`
- `tests/test_adaptation_cluster_bootstrap.py`: `ccd1cfdb2465fc402d85543e9097faf5a61ba8f4`

Executed: `PYTHONPATH=. pytest -q tests/test_adaptation_cluster_bootstrap.py`.

**Result: 5 passed in 0.09 seconds.** Coverage: paired whole-seed resampling, improved and opposing per-seed treatment effects, deterministic RNG, mismatched-seed refusal, per-seed follow-up horizon refusal, no-at-risk rejection, and invalid bootstrap parameter rejection.

Additionally, an event export completeness bug was fixed: `analyze_adaptation_events` now compares each run's declared `adaptation_total_event_count` with its actual CSV rows, preventing truncation of some events while keeping the job ID present. The aggregator-level and CLI integration regression tests have been committed but not yet executed locally.

**Scope:** This is a narrow, exact-source CPU validation of the pure bootstrap component, not a full repository checkout, GPU experiment, or verified improvement over baseline BGD.

## Exact-source event-analysis integration verification (2026-11-14)

After integrating the new cluster bootstrap into the event analyzer, four Python files were reconstructed byte-for-byte in the local isolated checkout and independently compared using `git hash-object` to the GitHub blob SHA:

- `src/drift_aware_bgd/adaptation_survival.py`: `6e7a48549612e30ed5c1108255b1000758d2f0c2`
- `src/drift_aware_bgd/adaptation_cluster_bootstrap.py`: `8d338afe86290ac61b1c362de068cf79521d2fee`
- `src/drift_aware_bgd/adaptation_event_analysis.py`: `33c16f091633aa4eec09778cfdadbe777d577220`
- `tests/test_adaptation_cluster_bootstrap.py`: `ccd1cfdb2465fc402d85543e9097faf5a61ba8f4`
- `tests/test_adaptation_event_analysis.py`: `86c88c68ab89627b383364348f30231c931ff77f`

Actual command: `PYTHONPATH=. python -m pytest -q tests/test_adaptation_cluster_bootstrap.py tests/test_adaptation_event_analysis.py`.

**Result: 16 passed in 0.13 seconds (Python 3.13.5 / pytest 9.0.2, CPU).** Tests include truncation of event-level CSV without losing the run ID, duplicate run refusal, matched-seed schedules, source data identities, stationary controls, missing calibration targets, reproducible clustered sampling, inverse seed effects, invalid horizons and missing recovery-at-risk episodes.

These files have no training/GPU dependencies. They validate event-level statistics and matching; they do not imply that `train_run`, the CLI entrypoint, every model, or GitHub Actions passes. The most recent observed GitHub Actions jobs still report failures with no exposed executable steps.

## Corrected identifiable recovery tails: 20 exact-source passing tests (2026-11-14)

After discovering that the restricted-mean recovery endpoint incorrectly rejected complete early recovery when the prespecified horizon exceeded the last event, the following code changes were applied: (i) accept a later horizon if Kaplan–Meier survival is exactly zero; (ii) continue to reject extrapolation if positive survival remains after censoring; (iii) apply the same rule independently to every paired method/seed in the whole-seed bootstrap.

Exact GitHub source blob and local `git hash-object` matched for:

- `adaptation_survival.py`: `e9929308f74cbf8156733c63fadbf20446893501`
- `adaptation_cluster_bootstrap.py`: `21d93101783733184f8174f6ebdb3355ab014ab4`
- `adaptation_event_analysis.py`: `33c16f091633aa4eec09778cfdadbe777d577220`
- `tests/test_survival_tail_identifiability.py`: `404b91b1b6320531ab260ff6b622156e8abd9389`
- `tests/test_adaptation_cluster_bootstrap.py`: `ccd1cfdb2465fc402d85543e9097faf5a61ba8f4`
- `tests/test_adaptation_event_analysis.py`: `86c88c68ab89627b383364348f30231c931ff77f`

Actual executed command: `PYTHONPATH=. python -m pytest -q tests/test_survival_tail_identifiability.py tests/test_adaptation_cluster_bootstrap.py tests/test_adaptation_event_analysis.py`.

**Result: 20 passed in 0.11 seconds.** These cover Kaplan–Meier tail identification, correct refusal after residual censoring, paired seed resampling, matching/missing events, deterministic percentile CIs, and event export safeguards. All tested source/test files had exactly matching Git blobs. The broader repository pytest and GPU/data pipelines remain unverified.

## Exact sign-flip feasibility floor and seed-count verification (2026-11-14)

Critical design audit: the 300-job primary proposal grid represents 4 methods × 5 seeds × 3 severity levels × 5 rates. With one declared treatment-versus-control comparison and two endpoints, this is 15 scientific conditions × 2 endpoints = **30 hypotheses**, not 75×2. With all three treatments versus control, it is **90 hypotheses**. Under the actual two-sided exact sign-flip statistic, five paired seeds have minimum p-value 2/32 = 0.0625. Consequently even a perfect five-seed directional outcome cannot pass nominal 0.05 or Holm 0.05, regardless of effect size.

The standalone `signflip_resolution.py` and its associated tests were reconstructed in a local Python 3.13.5 / pytest 9 CPU checkout. Local `git hash-object` exactly matched the GitHub blobs:

- `src/drift_aware_bgd/signflip_resolution.py`: `1f05c94410e32ba2c20e29118b98578833a922b7`
- `tests/test_signflip_resolution.py`: `849f104bb518a90188d6882412bb9f72acf35cd9`

Actual command: `PYTHONPATH=src python -m pytest -q tests/test_signflip_resolution.py`.

**Result: 6 passed in 0.03 seconds.** Tested: five-seed p floor, correct 30 vs 150 family counting, 11-seed first-Holm feasibility across 30 hypotheses, 13-seed first-Holm feasibility across 150, invalid inputs, deterministic MC numerical resolution.

Source changes add the feasibility report to single-treatment/multi-treatment inferential JSON; multi-treatment Holm/BH correction across all 90 declared hypotheses; a conservative exact p-value floor for artificially forced MC sign flips on small n; no-training `signflip-resolution` CLI; optional strict preflight before primary GPU script. **Integrated tests for CLI, inference, and shell preflight are authored but not yet full-checkout executed**. This standalone test does not establish any scientific model outcome or GPU availability.

## Automatic frozen-plan sign-flip preflight, exact-source isolated checks (2026-11-14)

The exact currently committed `src/drift_aware_bgd/signflip_plan_preflight.py` source blob `4044cc57d1db536f3631633833d0599aa0a0843f` was reconstructed in the container. `git hash-object` matched the connector-returned GitHub SHA exactly; `python -m py_compile` succeeded.

In `/mnt/data/signflip_plan_audit`, the module was imported with **minimal analytical stubs** for comparison protocol and suite method names and tested with deterministic mock `RunConfig`-shaped configurations. `PYTHONPATH=src python -m pytest -q tests/test_plan_isolated.py`: **8 passed in 0.04 seconds**. Coverage: 32-job/24-hypothesis counting, 12-seed reachability without any power claim, absent methods, omitted whole conditions when expected counts are pinned, mismatched RNG streams, unbalanced condition seeds, duplicate jobs, unexpected methods, predeclared hypothesis count and metric registry.

These checks exercise the exact plan-audit source code, **not** the whole GitHub checkout or exact repository `tests/test_signflip_plan_preflight.py` against the actual `RunConfig` / `study_planner`. Integrated regression tests are committed but await a full-source checkout. No GPU training or science performance data was generated.

## Distinguishing exact-test and Monte Carlo p-value resolution (2026-11-14)

Source files reconstructed locally and confirmed byte-for-byte via `git hash-object` against the latest GitHub blob IDs:

- `src/drift_aware_bgd/signflip_resolution.py`: `28da2bb6b69077f176a16fdedc5ea62296e64162`
- `src/drift_aware_bgd/signflip_plan_preflight.py`: `9940e6c49cf588ff95fa80ced478f046811faa1d`

Both compiled successfully. In `/mnt/data/signflip_plan_audit`, `PYTHONPATH=src python -m pytest -q tests/test_signflip_resolution.py tests/test_plan_isolated.py` produced **17 passed in 0.06 seconds**. The local test files are focused reconstructions, not SHA-identical copies of the repository's committed `tests/` files. Additional platform-specific modules `analysis`, `comparison_protocol` and `suite_audit` were replaced by minimal stubs for the plan-only checks; hence these are unit-component results, not full checkout results.

Verified mathematical cases include: five-seed exact p floor 0.0625; Holm feasibility under 30/90/150 hypotheses; exact-test reachable but MC-estimator unreachable for 20 paired seeds, 90 hypotheses and only 100 random permutations; estimator reachability with 50,000 permutations; strict seed/method and plan-dimension matching. A full real configuration-plan/CLI integration test remains pending.

## Final plan-resolution and finite-MC verification addendum (2026-11-14)

The source copies in the isolated workspace were updated to exactly match the latest GitHub blobs after integrating finite Monte Carlo sign-flip resolution:

- `src/drift_aware_bgd/signflip_resolution.py`: `25c7cce921c4b22c940e7d77d14e6fb5d076ff22`
- `src/drift_aware_bgd/signflip_plan_preflight.py`: `9940e6c49cf588ff95fa80ced478f046811faa1d`

Command executed: `PYTHONPATH=src python -m pytest -q tests/test_plan_isolated.py tests/test_signflip_resolution.py` from `/mnt/data/signflip_plan_audit`.

**Result: 18 passed in 0.06 seconds.** The implementation files are byte-for-byte Git-blob identical. The test files are isolated reproductions with simplified comparison-protocol, analysis-metric and suite-method modules, not the exact committed integration tests. The additional test verifies that a 20-seed family can satisfy exact two-sided sign-flip p-value granularity yet fail the actual Monte Carlo estimator's Holm resolution at 100 permutations, and pass the resolution threshold at 50,000 permutations.

`tests/test_signflip_plan_preflight.py`, `tests/test_signflip_plan_cli.py`, and the GitHub Actions real 64-job Gaussian plan exercise remain **authored/committed but not full-checkout executed**. This is not evidence of training effectiveness, numeric parity or working CI.
