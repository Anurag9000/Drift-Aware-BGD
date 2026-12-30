# Implementation and verification ledger

States are deliberately separated: CODED, VERIFIED, EXECUTED. A file existing in main does not imply a real-data result.

| Feature | Implementation state | Verification state |
|---|---|---|
| Config validation and immutable job fingerprints | Coded | Unit tests written |
| Original BGD mean/std equation structure | Coded | Numerical tests written; reference reproduction pending |
| Shared-output 200/200 MNIST MLP | Coded | Synthetic tests written |
| Exact five-domain balanced linear/cosine/power rates | Coded | Unit tests written |
| MNIST download, 55k/5k split and transformations | Coded | Real-data execution pending |
| Synthetic end-to-end dataset | Coded | CI job required |
| Causal prequential prediction and NLL | Coded | Unit and end-to-end tests written |
| Predictive-surprise multi-timescale detector | Coded | Synthetic tests written |
| Previous-gradient conflict ablation | Coded | Dedicated ablation pending |
| Page-Hinkley and River ADWIN adapters | Coded | Benchmark study pending |
| Original, constant, uniform, selective, oracle BGD variants | Coded | Numerical tests written |
| Atomic checkpoint and deterministic resume | Coded | End-to-end test written |
| Forgetting, BWT, retention AUC, ECE and detection scores | Coded | Unit tests written |
| Plan/execute/validate/aggregate/plot pipeline | Coded | Full pipeline execution pending |
| Scientific main 300-job registry | Coded | Main experiments not executed |
| Original-paper multinomial profile sampler | Coded | Exact historical empirical reproduction pending |
| Continuous geometric drift, recurrence, transient pulses | Coded | Real-data execution and verification pending |
| Classical SGD/Adam baseline adapters | Coded | Real-data baseline training pending |
| FOO-VB faithful baseline | NOT COMPLETE | Required |
| Li et al. 2021 Bayesian shift baseline | NOT COMPLETE | Required |
| Adaptation time and independent stationary reference calibration | Coded | Calibration training and scoring pending |
| Paired bootstrap, rate interaction and Pareto analysis | Coded | Main multi-seed results pending; stronger inferential tests remain |
| Full CUDA run and numerical stress verification | NOT EXECUTED | Required |

No scientific claim of improved accuracy, calibration or forgetting can be made before valid paired real-data runs.

Additional implemented planning: explicit SGD/Adam controls, Monte Carlo sample-count sweeps, fixed-example-exposure batch-size sweeps, and stress scenario registries. These are planned jobs only; no numerical advantage is claimed.

Independent evaluator-only stationary reference calibration has now been implemented as an optional CLI workflow. Full reference trainings remain unexecuted; adaptation-delay results are unavailable until their validation targets are produced.

## Additional source-level work

- Stationary same-distribution chunk restarts with evaluator-only chunk IDs and no true drift.
- Ground-truth nominal source-mixture rates and continuous rotation angular rates, held separately from the learner.
- Per-step source-mixture artifact validation and corrected first-visit retention/recurrence windows.
- Dedicated rate-selective BGD variant, fixed-exposure batch-size and Monte Carlo ablation planners.
- Reproducible independent validation stationary-domain targets for censored adaptation scoring.
- Tiny CPU synthetic full-pipeline smoke suite covering BGD variants, SGD/Adam and stress families.

## Verification blockage

GitHub Actions currently reports job failure within seconds while exposing no executed steps or logs through the connector. These failures do NOT establish that pytest assertions were run. All new components above are coded, but have not been verified by a passing local or hosted execution in this conversation.

## Required next milestones

1. Execute Python compileall, pytest, and the synthetic smoke suite successfully.
2. Reproduce numerical BGD updates against the pinned original reference and validate real-MNIST CUDA runs.
3. Integrate published FOO-VB and Li et al. change-adaptive Bayesian baselines faithfully.
4. Execute independent validation calibration, paired main runs and compute-matched studies.
5. Publish statistical analysis only from validated completed experiments.

## Original-source migration and proposal-exact implementation — 2026-11-11

| Work package | Coded | Executed/validated | Remaining |
|---|---|---|---|
| WP0 provenance | Pinned original and target revisions; active code source fingerprint now includes upstream | Verified matching Git blob SHA for all 23 nonmetadata upstream source files | Immutable experiment environment capture |
| WP1 upstream source import | 23 original nonmetadata files plus provenance and MIT license in upstream/bgd_original | Source integrity verified | Historical runtime verification |
| WP2 original optimizer parity | OriginalBGDAdapter backed by upstream BGD aggregate_grads and step; unit parity/resume tests added | NOT EXECUTED (GitHub Actions failure before visible test steps) | Run actual pytest and numerical parity |
| WP3 original paper benchmark | Historical source/sampler preserved | NOT EXECUTED | Original continuous Permuted-MNIST reproduction |
| WP4 controlled streams | Existing code preserved | Previously not executed scientifically | Full smoke and schedule audit |
| WP6 proposal detector | Proposal three-signal causal CUSUM, lagged KL/gradient evidence, frozen stationary calibration CLI | NOT EXECUTED | Fit reference from actual stationarity, detection performance |
| WP7 proposal VG-BGD | Selective/global/constant per-step injected variance variants; original source backend switch | NOT EXECUTED | End-to-end numerical verification |
| WP8–WP11 scientific study | Previously planned, no full verified runs | NOT EXECUTED | 100/300-run matrices, external baselines, ablation and manuscript |

The previous independent optimizer and exploratory diffusion remain in place. New tests, CLI paths and runbooks have not yet been executed on a complete checkout in this session; do not infer scientific findings from them.

## Source-first proposal planning and final interface (2026-11-11)

- Original 200/200 one-head FC2Layers source and original Xavier initialization are now selectable and encoded in ModelConfig; source-original and modern model logits have dedicated equality tests. CODED; full repository tests not yet successfully executed.
- Original continuous Permuted-MNIST profile functions are compared with the independently implemented reference probability table in source-derived tests. CODED; empirical historical sampler reproduction not executed.
- Separate planner stages `proposal` (300 planned jobs for five seeds) and `proposal_pilot` (12 jobs for one specified seed): source-authoritative original backend, frozen three-signal CUSUM, four method families. CODED; jobs not launched.
- Aggregated CSV includes backend, model source, initialization, and detector mode, preventing accidental interpretation of different implementations as one method. CODED; aggregate smoke not executed.
- Stationary CUSUM fitter now requires completed validation-source manifests, complete summaries and complete prequential traces. CODED; no calibration was fit in this session.
- Actual GitHub Actions runs are reported as failed without exposed executed job steps; neither success nor Python failure has been demonstrated. Manual local isolated test harness (reconstructed core, not complete repository) passed 8 optimizer parity/checkpoint tests and 4 diffusion/CUSUM checks. The entire repository's pytest and true scientific validation remain PENDING.

## Budget-matched constant proposal control

- Implemented original-BGD selective validation-trace collector, analytic constant process-noise matching, source/seed/step/fingerprint validation, frozen SHA256 provenance, `calibrate-proposal-constant` CLI, `--constant-budget` planning and original-BGD proposal-stage acceptance guard: CODED.
- Confirmatory `proposal` stage now requires a real frozen budget reference; exploratory `proposal_pilot` remains accessible without one.
- Budget-target collection and matched-control real-data execution: NOT EXECUTED. The resulting control matches **mean added Q**, not all downstream uncertainty or compute.

## Historical permutation fidelity improvement

- Original continuous Permuted-MNIST permutation sequence now uses separately seeded Python `random.Random` matching original main.py, with a 10-domain 93,800-batch reference configuration, documented modern emulation and tests. CODED; historical full run NOT EXECUTED. Original source sampler RNG/evaluation differences remain documented.

## Scientific comparison stratification

- Analysis design groups now include optimizer backend, source architecture, initialization, detector mode and frozen budget fingerprint; unsupported cross-backend pairing is prevented. CODED; full analytic suite execution pending.
- Added dedicated paired proposal-selective versus original, proposal-constant and proposal-global effect/interaction tables. CODED; awaiting completed seed-level data.
- Run validator now checks explicit source-original identity fields against its frozen config. CODED; execution pending.

## Calibration provenance hardening

- Stationary CUSUM fitter now requires independent seed IDs, contiguous full traces, matching completed summaries and exactly one code fingerprint; the frozen document records its source revision. CODED.
- Loading a frozen CUSUM or constant-budget document now rejects a different source revision. Detector calibration content SHA256 is part of each scientific job configuration and analysis design group. CODED; passing integration tests still pending.
- Confirmatory proposal matrix now requires both frozen detector-document and matched-injected-variance-document fingerprints. Exploratory pilots are explicitly separate.

## Posterior-motion attribution

- Runner now records total lagged KL and likelihood-update-only KL separately. Proposal default uses lagged **total** KL, preserving the specified method. Optional `kl_evidence_basis=likelihood_only` is a distinct diagnostic ablation that removes direct process-variance inflation from the KL evidence; it cannot be pooled with the original specified detector. CODED, not empirically validated.

## Experiment-seed independence and detector-type enforcement

- proposal_pilot now rejects scientific seeds 41–45; pilot runs must use separate engineering seeds (e.g. 901), and the runbook was corrected. CODED, tests added.
- Three-signal posterior-KL detector is rejected for SGD/Adam point estimators because their posterior-KL signal is undefined. CODED, tests added.

## Source-first staged runner

- `scripts/run_source_first_pipeline.sh` implements a fail-fast mode-driven path: compile+pytest+synthetic smoke, independent stationary CUSUM calibration, independent selective Q-budget calibration, original-BGD pilot seed 901, confirmatory seeds 41–45, and separate 2019 original-paper emulation. CODED, with frozen configs and protocol tests. The user's CUDA/server execution remains NOT EXECUTED.

## Fail-closed synthetic source reuse

- `scripts/smoke_suite.py` no longer treats an old source revision's valid-looking result as an executed test of new source. The staged pipeline uses a source-fingerprint-qualified smoke directory. CODED, execution pending.

## Original source integrity guard

- Added standalone Python verifier for all 23 pinned non-metadata original blobs using their Git object hashes and preflight in staged runner. The source-original optimizer/MLP/initialization loader now fails closed when any of those three originals is modified. CODED; full project test execution pending.

## Source-original experimental model lock

- Confirmatory and pilot proposal planners now require not merely original optimizer updates but also the actual original 200–200 shared-head FC2Layers architecture and legacy Xavier initialization. Generic modern architectures are disallowed in the source-first reference study. CODED, tests added.

## Two-source CUSUM alarm budget calibration

- A separate stationary holdout calibration stream can now select `cusum_kappa` and `cusum_high` against a prespecified false-alarm budget without using normalizer-fit or held-out scientific data. Detector state resets for each holdout seed. CODED; actual held-out FPR results NOT EXECUTED.
- CUSUM calibration records whether thresholds were fitted; a calibrated threshold artifact will be required before confirmatory `proposal` plans. Pilot uses explicit exploratory settings.

## Independent alarm-rate calibration

- Stationary source-normalization and threshold selection now use disjoint holdout seeds 9701 and 9703, with frozen candidate grid and target false-alarm budget. CUSUM CLI imports calibrated threshold settings; confirmatory planner requires them. CODED; actual FPR results NOT EXECUTED.

## Scientific test separation

- Stage runner now uses the untouched test split for confirmatory `primary` jobs and validation for all calibration/pilot stages, with manifest-based prevention of cross-split result reuse. CODED, unexecuted on real data.

## Executed evidence in current implementation pass

- Isolated local CPU core with the exact pinned original optimizer Git blob SHA: **12/12 pytest tests PASSED** on Python 3.13.5 / torch 2.10.0 CPU. This does NOT mean the entire GitHub project passed.
- Latest GitHub Actions job on main reports failure with no exposed test steps or logs; cause unverified.
- Complete checkout pytest, smoke, calibration, historical 2019 reproduction, GPU and 300-job scientific matrix: still NOT EXECUTED / NOT VERIFIED.
- Detailed evidence and boundaries: `docs/VERIFICATION_EVIDENCE.md`.

## Calibration blocking bug fixed — configuration loading

- Found invalid staged budget-validation JSON: diffusion `proposal_selective` with detector disabled. `RunConfig.load` validated before `--cusum-calibration` was applied, making the documented pipeline fail before training. Corrected staged JSON to `diffusion=none` and added CLI `--method proposal_selective` alongside frozen calibration, plus config regression tests. CODED, awaiting full-checkout execution.

## Source-original end-to-end smoke coverage

- Synthetic integration suite now includes direct original-source BGD with the original MLP and Xavier initialization, the historical paper-profile environment, and source-original proposal constant/global/selective policies using an explicitly synthetic (non-scientific) CUSUM reference. It checks completed-run validation and source/backend identity. CODED; complete repo pytest and synthetic smoke execution remain pending.

## CLI staging regression tests

- Added CLI _base_config integration tests for budget staging, frozen CUSUM activation, source fingerprint rejection and selective diffusion without an enabled detector. Synthetic calibration fixtures only; complete checkout execution still pending.

## Disjoint calibration-stream seed protection

- CUSUM normalizer and stationary threshold holdout now check both top-level model seed and source training-stream seed for overlap, not just run seed; duplicate validation streams are refused even in distinct directories. Added end-to-end synthetic two-source fitter tests. CODED; complete checkout execution pending.

## Validation class-bias correction — data split

- The class-stratified train/validation splitter previously concatenated each class block, while evaluator subsampled the first 1000 items. That selected a class-biased MNIST validation prefix, invalidating representative validation accuracy/retention. Validation and training split indices now receive a deterministic post-stratification shuffle; exact per-class split counts and disjointness are retained. Historical all-training-data (validation_size=0) explicitly retains native MNIST index order. Added class-distribution, disjointness, reproducibility and eval-prefix regression tests. CODED; complete checkout and real MNIST validation execution pending.

## Evaluator-only stratified subset safeguard

- build_eval_sets now selects deterministic class-stratified evaluator subsets (fixed seed 131071, independent of training seeds and task metadata) whenever fewer than all examples are evaluated. All domains share identical base examples. Full historical test evaluation keeps native order. Tests cover class counts, determinism and full-order fidelity. CODED; complete repository execution pending.

## Original sampler NumPy-fidelity option

- Added StreamConfig.paper_sampler_backend with legacy_numpy option restricted to paper_profile. Original-paper reproduction config now uses per-source NumPy full-pool permutation on positive source probability, consuming draws even when sampled count is zero. RNG state is checkpointed. CODED; historical task-categorical RNG remains a documented difference and full MNIST result reproduction is unexecuted.

## FOO-VB upstream baseline provenance

- Pinned and vendored original MIT-licensed multivariate FOO-VB (chenzeno/FOO-VB revision 5aa9aaa4ce10705b0ef40a8e52076486c33df854), five source files unchanged. CODED for source preservation only; modern matrix optimizer adapter, exact parity, matched GPU experiments and scientific comparison remain NOT IMPLEMENTED or NOT EXECUTED.

## External baseline source-integrity enforcement

- Original-source integrity verifier now covers official FOO-VB's five MIT-licensed tracked files. Source fingerprint includes both pinned BGD and FOO-VB Python sources (and license metadata), while explicit custom package-directory fingerprints remain path-independent. Staged verify command checks both snapshots. CODED; no FOO-VB matrix training or comparisons performed.

## Matrix FOO-VB numerical foundation

- Added standalone modern matrix-normal sampling, full factor covariance mean update, strict SPD matrix fixed-point solver and residual tests based on official FOO-VB; original source remains untouched. SOURCE CODED, local isolated SPD residual calculations checked, complete-repo pytest UNEXECUTED. Complete FOO-VB optimizer/experiments NOT IMPLEMENTED. Full protocol distinctions documented in docs/FOO_VB_REFERENCE_AUDIT.md.

## Source-based matrix FOO-VB optimizer acceptance suite

- Implemented standalone `MatrixFOOVB` with layerwise matrix-normal parameters, original MC contractions, source-fixed-point A/B updates, complete accumulator/posterior state, explicit random generator and checkpoint replay. Added `tests/test_foo_vb_matrix.py` to compare all gradient contractions with unchanged official FOO-VB `utils.py`, validate original mean and nonlinear factor equations, reject partial updates, and run a tiny differentiable cross-entropy training+resume. All these changes are CODED but the full repository test execution has NOT been verified. The FOO-VB optimizer remains intentionally unregistered in the scientific run matrix until source-authoritative trajectories, matched image preprocessing, compute budget and GPU validation pass.

## Executable tiny matrix FOO-VB smoke in CI and source-first preflight

- `scripts/smoke_foo_vb_matrix.py` runs several synthetic multiclass cross-entropy MC gradient/factor updates on a small network and checks exact uninterrupted-vs-resumed posterior tensors; it always re-executes, refusing reuse from a different source fingerprint. Integrated with `scripts/run_source_first_pipeline.sh verify` and the CI workflow. CODED, full checkout execution and real MNIST/CUDA parity still PENDING.

## Stationary detector FPR uncertainty reporting

- Original fitter selected CUSUM thresholds on observed alarms/1000 steps without quantifying finite-holdout uncertainty; a zero-event 1000-step holdout can still have an illustrative IID 95% upper bound around 2.99 alarms/1000. Added exact one-sided binomial diagnostic, per-run alarm counts and explicit warnings that CUSUM dependence invalidates IID confidence guarantees. Threshold acceptance remains prespecified empirical validation, not a claimed population false-alarm guarantee. CODED, full checkout not yet executed.

## Multi-seed stationary FPR confirmation gate

- Added separate source-original stationary holdout configs for seeds 9704 and 9705, alongside 9703. Source-first calibration runs and validates all three before freezing detector thresholds. Detector config records independent holdout count/steps; proposal confirmatory plan refuses fewer than three distinct runs or fewer than 3000 stationary minibatches. Added planner, CLI, and config tests. CODED, all real-data runs pending.

## No-retuning stationary CUSUM audit stage

- Added stationary audit configurations seeds 9706 and 9707, each with 1000 validation minibatches. The source-first pipeline runs both, checks completed traces, audits the previously selected CUSUM without retuning, and aborts before process-noise validation if independent pooled empirical alarm rate exceeds the frozen budget. The confirmatory planner requires the matching passed-audit SHA256 provenance. CODED; GPU/real-data execution remains pending.

## CUSUM audit regression coverage

- Added synthetic integrity tests for no-retuning stationary audit PASS/FAIL outcomes, reused calibration/test seeds, trace/config digest tampering, audit immutability, frozen calibration SHA binding and insufficient audit evidence. Added configuration checks for independent audit seeds 9706/9707. CODED; these tests still require execution from a full source checkout.

## Fix scientific integrity digest shadowing and audit stratification

- Corrected `validate_run`: an in-loop source-count variable no longer overwrites the expected config SHA256 returned in audit metadata. This was a latent result-integrity reporting error for non-paper runs. Aggregation and statistical/plot design stratification now carry the frozen detector audit SHA256, preventing mixing conditions bound to different independent detector-audit documents. Added CPU synthetic SHA reporting and design-isolation tests. CODED; full checkout not run.

## Stationary false-active occupancy is now a selection and audit gate

- Counting only CUSUM threshold-crossing events misses a detector that fires once and stays active throughout a stationary stream. Selection now requires both the predeclared event rate <=1/1000 minibatches and stationary active-time fraction <=5%, with longest continuous false-activation run and per-run metrics recorded. Independent no-retuning audit enforces both frozen criteria. Added saturated-detector regression tests. CODED; population FPR is not guaranteed and real validation is pending.

## Process-variance budget provenance hardening

- The constant-diffusion budget fitter now validates each original-source BGD run's complete RunConfig SHA256, rejects recycled model/training seeds, requires original architecture and provenance-matched frozen detector and passed audit, reports per-run injected-Q estimates and between-run variability, and records source-run count and total calibration steps in DiffusionConfig. Added budget estimator regression tests including multi-run matching. CODED; real-data execution pending.

## Replicated injected-Q matching controls

- Added selective VG-BGD validation seeds 9710/9711 in addition to 9702, to freeze a mean injected process-noise budget pooled over >=6000 steps from >=3 unique seeded runs. Source-first calibration now runs and checks all three with identical frozen detector/audit provenance. Confirmatory proposal planning refuses one-seed budget documents. Added CLI/config/planner integrity tests. CODED; complete checkout and GPU data execution remain pending.

## Current verification limitation

- Source-first original-BGD and FOO-VB source provenance, three-held-out threshold calibration, independent CUSUM audit, occupancy control, three-seed injected-Q matching, CLI proof binding and statistical provenance checks are CODED and pushed to main. Full-checkout pytest and end-to-end synthetic integration tests have not run here; GitHub Actions returns failure with zero exposed steps. Local isolated original-BGD 12-test CPU harness retested PASS (2026-11-11), but must not be conflated with complete suite. Real MNIST, stationary calibration/audits, historical-paper emulation, FOO-VB matrix baseline parity, CUDA runs, and 300-job confirmatory study remain UNEXECUTED.

## Planned-job identity must match stored valid-run identity

- Fixed a scientific result-reuse bug: the execution planner previously accepted any individually valid completed artifact in the output directory, without checking whether its manifest configuration digest matched the planned job. Aggregation likewise labeled the metrics of a valid run with planned-method metadata even when those configurations differed. Both now fail closed on planned-vs-recorded digest mismatch; added end-to-end synthetic tests for rejected mismatches and permitted exact matches. CODED; full-checkout tests pending.

## Causal CUSUM startup warmup bug fixed

- Discovered proposal_cusum ignored the configured `warmup_steps`, so initial network learning could spuriously trigger drift adaptation. `observe()` now increments the causal clock but holds CUSUM and adaptation at zero throughout its configured warmup. The warmup policy is included in frozen signal-calibration provenance and matched to threshold and audit runs. Zero warmup is explicitly allowed only in proposal CUSUM stress tests; EMA retains its prior >=2 constraint. Tests cover suppression and subsequent activation. CODED; full repository test run remains pending.

## Correct post-warmup FPR denominator

- Previously the 200-minibatch configured CUSUM warmup was ignored by production and by replay. With causal warmup implemented, replay now excludes its elapsed steps from the denominator for empirical alarms/1000, occupancy and illustrative IID confidence bounds. Raw exposure and eligible post-warmup exposure are reported separately; zero eligible observations fail loudly. Added regression tests including a one-alarm 800-step eligible window. CODED; complete checkout validation pending.

## Normalizer-to-detector warmup alignment and SHA guard

- Frozen stationary CUSUM normalizers now exclude initial `warmup_steps` observations after checking every row's index, matching the deployed CUSUM detection population; usable sample count and excluded startup steps are logged separately. Normalizer and threshold-holdout manifests must pass full `RunConfig.from_dict().digest()` verification and original-model checks (200-width source MLP, legacy Xavier), preventing mislabeled or mutated calibration data. Tests use full manifests with matching digests and explicitly test post-warmup median and tampered SHA rejection. CODED; full-checkout integration remains unexecuted.

## Frozen stationary source protocol consistency

- Added a frozen normalizer-side model/stream protocol record: original MLP and initialization, BGD hyperparameters, dataset/stationarity/severity, domain count, batch and split sizes, stationary domain, prediction interval and KL evidence basis. Threshold-selection streams and independently seeded no-retuning audit runs must exactly match those conditions; RNG seeds and run lengths remain independently variable. A valid SHA alone is insufficient when the source model or hyperparameters differ. Added audit rejection regression tests for a different source BGD standard-deviation parameter. CODED, full checkout tests pending.

## Frozen detector model/source compatibility at CLI load time

- `--cusum-calibration` now fails unless its frozen `stationary_reference_protocol` agrees with the proposed source-original architecture, BGD configuration, data source, batch size, number of domains, validation size, evaluation sample size, and prequential prediction interval. Scenario, severity, transition duration, and RNG seeds intentionally remain free for research sweeps. This closes an artifact mismatch gap between offline detector calibration and online scientific execution. Added CLI rejection tests for batch and architecture mismatches plus a threshold-fitter source hyperparameter mismatch test. CODED; full-checkout pytest and CUDA remain unexecuted.

## Active posterior-feedback stationary audit

- Added a separate active-proposal-selective VG-BGD stationary audit that checks actual closed-loop prequential alarm transitions, eligible post-warmup false-activation occupancy, and mean injected-Q exposure normalized by the configured maximum process-variance cap. It consumes immutable frozen normalizer/threshold and passed passive-audit documents; it cannot retune thresholds. The CLI now supports `audit-closed-loop` and an independently pinned `--closed-loop-audit`; confirmatory proposal plans require the passed closed-loop artifact and aggregation keys carry its SHA256. CODED, no real-data closed-loop validation executed.

## Closed-loop pipeline integration

- Pipeline now runs two separate active stationary proposal-selective reference jobs (9720, 9721), executes immutable `audit-closed-loop`, and refuses confirmatory planning unless its passed SHA-bound artifact is provided. Budget-calibration runs subsequently carry the same proof. Aggregate and statistical-design keys include the closed-loop proof identity. CODED; actual GPU and real-data closed-loop experiments have not been run.

## Correct stationary closed-loop variance normalization and Q provenance

- Corrected closed-loop stationary mean-Q denominator to source-VG-BGD's reachable maximum `std_init² * min(diffusion.strength, max_added_variance_ratio)` rather than `std_init² * max_added_variance_ratio` (500x discrepancy at proposal defaults). Budget fitter and loader now bind to frozen passed closed-loop proof SHA256 as well as CUSUM calibration and passive audit SHA256, so a process-variance control from an unverified detector cannot silently join confirmatory results. CODED; source-first experiments not executed.

## Closed-loop proof regression compatibility

- Updated budget test fixtures to carry the distinct, passed closed-loop verification SHA256 and confirm rejection of budgets paired with a different closed-loop audit. Updated the fully verified confirmatory planning fixture and the one-seed Q budget rejection test so new closed-loop gating cannot mask older safeguards. Added explicit absence-of-feedback-proof and CLI frozen-document binding/tampering tests. CODED, full checkout unexecuted.

## Idempotent source-first training stages

- Added `ensure-run`, a single-run command that validates the existing output directory against the exact config SHA, source-code fingerprint and requested validation/test split before reuse, resumes only a partial/incomplete job with a matching full checkpoint, rejects incomplete/no-checkpoint runs, and validates all completed traces before declaring success. The long-running staged pipeline now invokes `ensure-run` for calibration, closed-loop feedback, variance-budget references and historical paper reproduction. Interrupted calibration can resume safely from existing checkpoints without silently overwriting scientific results. CODED; complete checkout execution is pending.

## New closed-loop audit + restart safety validation ledger

- Closed-loop stationary VG-BGD feedback evaluator verifies event/occupancy, sub-alarm injected-Q leakage normalized to the reachable limit, frozen thresholds and passive audit, distinct RNG seeds, and full source fingerprints. Synthetic regression tests exercise quiet, permanently active, subthreshold diffusion, reused seeds, changed source hyperparameters, failed passive attestation, trace corruption and artifact immutability.
- Source-first calibration now runs independent-seed active stationary references 9720/9721 and requires a passed frozen closed-loop proof before fitting the three-seed constant-Q budget. Confirmatory planner and CSV/statistical design fingerprints include this proof; constant-budget calibrator binds to it.
- An idempotent `ensure-run` CLI supports safe full-run reuse and checkpoint resume, with regression tests for configuration mismatch, split mismatch and corrupt/missing artifacts. New static tests verify shell syntax and staged calibration order.
- **Status:** CODED and pushed to main; GitHub complete checkout/pytest, synthetic smoke suite, real MNIST and GPU validation remain UNEXECUTED here.

## Active feedback audit regression isolation

- `tests/test_closed_loop_audit.py` now includes a 2400-observation case with one stationary alarm: the event frequency is below 1/1000, but the false-active occupancy is 50%, so the closed-loop audit must still reject the run. Separate tests cover persistent subthreshold injected variance with zero alarms, correct frozen hashes, seed/protocol leakage, malformed traces, and immutability. Added idempotent `ensure-run` tests for reuse, resume and corruption. These remain code-complete but unexecuted in a full checkout.

## Independently replayed CUSUM causal state in closed-loop audit

- Closed-loop validation now independently reconstructs frozen `ThreeSignalCUSUM.observe()` at every minibatch using only logged prequential surprise plus previous-step KL and gradient-conflict evidence. The audit compares recomputed alarm, active-time and volatility with trainer-recorded values, checks `applied_volatility` for proposal-selective adaptation, and bounds actual injected Q by the *current step's* detected volatility and gate<=1 (not merely the global variance cap). This catches self-reported or mislabeled detector traces and injection when current drift evidence is zero. Synthetic trace fixtures/regression coverage will be updated to match the causal equations. CODED; complete checkout tests not executed.

## Closed-loop posterior diffusion floor + source mean-gate invariant

- Stationary auditor now rejects a model that reports positive detector volatility but fails to inject minimum process noise required by the configured `min_gate`; this prevents no-op adaptations passing solely through zero injected Q. In the uncapped process-noise regime it also independently recomputes the exact source identity `mean(Q)=std_init² * strength * volatility * mean_gate`, using the reported source `mean_gate` and guarding its allowable range. Synthetic fixtures emit coherent mean-gate values, and tests corrupt either Q or gate. CODED; full-checkout execution pending.

## Central predeclared scientific RNG seed partitions

- Added `seed_splits.py` as the common source of truth for mutually exclusive stages: confirmatory 41–45; engineering 901; normalizer 9701; threshold 9703–9705; passive audit 9706–9707; process-noise budget 9702/9710/9711; active feedback audit 9720/9721. Calibration/threshold fitting, passive and active audits, and budget fitting now fail closed on other stages' reserved model OR training-stream seeds. Additional unreserved independent replicate seeds remain allowed; this does not establish disjoint MNIST examples. Added role-partition unit tests. CODED; full repository tests not executed.

## Deterministic immutable-stage restart

- Added `frozen_artifacts.write_or_revalidate` and explicit `--reuse-if-valid` to CUSUM normalizer/threshold freezing, passive stationary audit, active feedback audit, and matched-Q budget calibration. If an output already exists, a temporary document is deterministically regenerated from current source traces and settings; the original is reused *only if its bytes are identical*. Changed evidence or conditions fail closed; no artifact is overwritten. Source-first calibration script invokes safe reuse for all four stages, extending `ensure-run` resumability beyond neural-network checkpoints. Added standalone tests covering identical reuse, altered provenance rejection, explicit opt-in, corrupted destination and failed producers. CODED; full checkout pytest unexecuted.

## Synthetic smoke-run artifact identity safeguard

- Fixed both source-original and modern synthetic smoke-suite reuse paths to verify stored manifest config SHA256 equals the freshly planned case config SHA256, in addition to full run validation and source fingerprint. Previously a valid outcome for a different parameterization could be reused under the same smoke case label. Added real tiny synthetic completion regression and fresh-output test. CODED; full checkout pytest and synthetic integration run remain unexecuted.

## Crash-safe first publication of frozen evidence

- `frozen_artifacts.write_or_revalidate` now writes a *new* frozen document to a target-filesystem staging directory before atomically publishing it using `os.link` (no replacement/no overwrite). A producer/JSON serialization exception cannot leave a partial permanent calibration/audit file. New tests intentionally write half a JSON document then raise, requiring no published file and no residual staging directory. Original immutable byte-for-byte recomputation and existing-document verification remain intact. CODED, full pytest unexecuted.

## Verified isolated immutable-artifact helper

- Independently exercised the isolated frozen-artifact module with pytest after adding no-clobber atomic publication: 7/7 local temporary-environment tests PASS and py_compile PASS (2026-11-12). The repository's complete test suite and actual MNIST/closed-loop research stages still have no execution evidence. No model performance claim is made.

## Primary matrix execution completeness and post-training acceptance

- Fixed source-first bash runner's silent `LIMIT=1` default: `pilot` still executes one job by default, but `primary` now executes the full planned 5-rate x 3-severity x 5-seed x 4-method confirmatory matrix by default (`LIMIT=0`), with explicit nonnegative `LIMIT` override. `run-plan` now refuses to advance after training unless the result reports completed, passes the full current-code `validate_run` scientific audit, and matches the exact planned SHA256. Added source-level regression assertions and shell syntax verification; full GPU training remains unexecuted.

## Confirmatory and engineering seed role enforcement at planner

- The proposal planner now rejects empty/duplicate seed lists, refuses engineering pilots with normalizer/threshold/passive-audit/closed-loop/budget/confirmatory reserved seeds, and permits confirmatory `proposal` jobs only with the predeclared scientific seeds 41–45. Subsets of those five seeds remain usable for isolated test planning; the staged primary runner requests all five. Added negative regression tests for cross-role leakage. CODED; full checkout not run.

## Do not silently resume corrupted completed planned jobs

- `run-plan` now refuses negative job limits, rejects a previously completed run if its full scientific validation fails even when its final checkpoint is present, and only resumes explicitly partial/incomplete work. It still reuses previously complete results only with matching planned SHA, evaluation split and current source fingerprint. Added tiny synthetic regression that deliberately truncates a completed run's trace while leaving the checkpoint and requires a hard failure without repair. CODED; full checkout pytest pending.

## Matrix FOO-VB KL gap closed at source level

- Implemented exact layerwise matrix-normal KL for q(updated)||q(previous) via small factor solves and determinant identities, preserving the common trainer's KL direction without assembling covariance over all network parameters. Added numerical tests against an explicit toy Kronecker Gaussian. This is CODED; whole-checkout execution and author-trajectory parity still outstanding.

## Standalone FOO-VB promoted to explicitly experimental trainer backend

- Added `optimizer=foo_vb` to the normal RunConfig/CLI as an **experimental, unvalidated** Bayesian baseline with its own alpha/eta, matrix-normal posterior and full saved factors. The shared online pipeline now supports FOO-VB MC predictions and summed-minibatch MC gradients, original matrix fixed-point updates, independent evaluators, optimizer-state checkpoint/resume, per-step posterior KL, trace validation, and method-specific backend identity in aggregation. Its `diffusion` must remain `none`; `proposal_cusum` is not authorized for this comparator; no 300-job VG-BGD stage includes it automatically. Source-level integration CODED, full-stack CPU/GPU execution and author end-to-end parity remain pending.

## FOO-VB trainer acceptance tests and separate pilot

- Added real four-update CPU task-free training/validation tests for `optimizer=foo_vb` on the shared stream, independently seeded interrupted/resumed versus uninterrupted posterior/trace assertions, config/CLI incompatibility tests and explicit matrix backend identity. Added four-step synthetic smoke JSON, exploratory 200-step MNIST validation pilot JSON and `scripts/run_foo_vb_validation.sh`. This raises FOO-VB from a standalone optimizer to a CODED experimental whole-trainer backend. **Tests are written; full checkout and real CUDA/MNIST executions pending.** These experimental runs cannot be presented as source-author FOO-VB reproduction or compute-matched Bayesian comparisons.

## Li et al. VBS original-source preservation

- Selected and preserved 17 unchanged, MIT-licensed Li et al. (2021) VBS reference source files (toy, real-data and deep-learning drivers/utilities) pinned to `e48456d852b51594a053ae5d7ed59684cb0f8eaf`. Added Git blob SHA verifier, integrity tests, methods-specific reference audit and common scientific source fingerprint inclusion. **Source preservation CODED; true PyTorch VBS branching, Bayesian evidence, hypothesis posterior state, beam pruning, prediction and experimental integration remain NOT IMPLEMENTED.** Full checkout VBS integrity verification pending.

## Source-first VBS provenance verification gate

- Source-first verify mode and CI now call `scripts/verify_vbs_integrity.py` alongside the original BGD and FOO-VB blob verifiers. The 17 copied Git tree blobs matched original upstream SHA identifiers at commit `fd691dcfa89b5769c61efa3c5ee5377d3a4a3506`. Whole-checkout Python verifier/CI execution is pending; future PyTorch VBS model integration remains separate work.

## Executable VBS toy Gaussian beam search port

- Implemented a source-oriented, checkpointable conjugate Gaussian 1D VBS with independently maintained hypotheses, source-equivalent change/stay conditional updates and ELBO scores, beam pruning, predictive mixture and saved branching history. Added exact original-author toy parity tests for beam sizes 1/2/3/4 and checkpoint replay. Independently exercised an equivalent isolated Python/NumPy comparison locally on seven observations: all final beam scores, means and variances matched to within printed 1e-10 resolution, and checkpoint resume matched. Full checkout source-import parity tests have NOT executed. Neural PyTorch VBS, complex ELBO evidence and GPU/multi-seed benchmark integration remain NOT IMPLEMENTED.

## Neural VBS evidence-scoring and source-diversified beam component

- Added source-form ELBO-conditioned stay/jump log Bernoulli scoring, stable log-sigmoid, normalized beam-mixture weights and the original authors' combination-search parent-diversity pruning. Added regression tests comparing beam indices with the pinned 2021 authors' `real_data/vbs.py` across five candidate configurations. **CODED, not yet integrated with an end-to-end neural variational candidate trainer.**

## Neural VBS posterior and candidate-learning core

- Added separately configured online neural VBS with independently updated Gaussian variational posteriors, original-paper jump/stay prior factor broadening, child-specific Monte Carlo ELBO optimization, source-style Bayesian change scores, diverse beam pruning, predictive mixture, independent train/pred RNGs, and full posterior/branch/checkpoint state. This is a **new source-aligned minibatch adaptation**, not a reproduction of TF1 VBS neural CNN/ELBO experiments; the shared runner, synthetic end-to-end tests, original neural benchmarks and compute-matched fairness are still outstanding.

## Isolated online neural VBS experiment runner

- Implemented `vbs_experiment.py`: separate VBS-only typed settings, SHA256-protected manifests, hidden task metadata separation, independent train/predict/eval RNGs, prequential learner trace, evaluator-only source truth, complete hypothesis/pseudo-posterior/RNG/stream checkpoint, partial recovery and independent final held-out domains. Method identity is strictly `vbs_neural_experimental`, explicitly rejects claims of original-author reproduction. Added separate `validate_vbs_experiment` to check completion, trace ordering, implementation fingerprint, oracle-label leakage, saved branch states and compute counters. **Whole checkout and real-data runner execution remain unverified.**

## Neural VBS synthetic and real-data pilot entrypoints

- Added separate four-update synthetic smoke and 40-update permuted-MNIST exploratory validation config, plus fail-fast script `scripts/run_vbs_neural.sh` with source-integrity preflight. Added CLI `vbs-neural` and `vbs-validate`. VBS outputs are namespaced separately, and never enter BGD's confirmatory plans. Full neural VBS execution, source neural paper replication and comparison remain unverified.

## Neural VBS full CPU smoke and replay regression coverage

- Added isolated tiny network tests for actual variational jump/stay branching, bounded beam sizes, conditional scores, training/evidence count, eval-RNG isolation (held-out predictions do not change subsequent learning), bitwise posterior replay after checkpoint, architecture mismatch/NaN rejection. Added four-step synthetic end-to-end tests for separate VBS manifest, prequential/evaluator truth isolation, validation and truncated-then-resumed checkpoint exact trajectory, and deliberate hidden-domain trace corruption. **Tests written and pushed; whole checkout execution not verified.**

## Exact VBS training-MC forward versus backward accounting

- Corrected neural VBS training compute metric: implementation averages `train_mc` sampled likelihood graphs and calls PyTorch autograd `.backward()` once, so `training_backwards` counts optimizer steps while `training_forwards` counts stochastic MC forward graphs. Added invariant `training_forwards == training_backwards * train_mc`, fixed validator's lower bound for first-hypothesis training and added explicit 3-MC/2-step regression. Previous counts had incorrectly presented every MC forward as an independent backward operation. **Tests written, not executed in full checkout.**

## Idempotent neural VBS experiment CLI

- Added explicit `--ensure` for `vbs-neural`: completed artifacts are reused only after independent VBS trace/checkpoint validation and exact configuration/source/split proof; partial artifacts resume from their checkpoint; mismatched source revision, invalid completed traces and orphaned artifacts fail closed. Both separate VBS validation scripts invoke `--ensure`, making exploratory CPU and MNIST stages safely restartable without altering the primary BGD framework.

## VBS cryptographic trace/checkpoint integrity gate

- Completed neural VBS summaries now record SHA256 of actual prequential traces, evaluator-private hidden-truth trace and full checkpoint bytes. Standalone VBS validator recomputes and compares those hashes independently of numeric/structural checks, including plausible in-range trace changes and append-only checkpoint tampering. Added explicit tampering regression tests. Historical results that lack these new attestation fields deliberately fail validation rather than being silently relabeled. **CODED, full checkout not yet run.**

## VBS no-broadening ablation fidelity

- Added source-consistent `broaden_factor==1.0` no-jump branch path (VCL-style sequential variational updating) rather than mistakenly creating two statistically identical change/stay branches. Added 4-update regression checking single hypothesis, zero change probability, no jump decisions and source-consistent compute budget. CODED, full pytest pending.

## VBS bounded hypothesis history

- Added source-aligned `decision_history_limit=2000`, with tail truncation on every neural VBS candidate, full configuration fingerprinting, bounds-aware checkpoint loading and evaluator validation, plus 7-step suffix/history/bitwise-resume regression. The learned posterior/evidence are unchanged; only old, no-longer-used decision strings are truncated. CODED; local core acceptance pending for this patch.

## VBS real predictor compute decomposition

- Neural VBS now logs separate online-prequential and evaluator-only posterior-predictive forward counts in addition to total predictive calls. Checkpoint state and standalone completed-run validation enforce `prediction_forwards = online_prediction_forwards + evaluation_forwards`; model-ELBO evidence MC calls remain separate. This prevents incorrectly attributing held-out domain testing to a task-free learner's adaptation budget. Added regression exercising held-out calls without additional online predictions. CODED, whole-checkout execution pending.

## VBS failure-atomic checkpoint loading safeguards

- VBS neural load now validates saved posterior parameter floating dtypes against the source model and verifies both prediction sub-budget sums and training MC-forward/backward accounting **before mutating any live posterior or RNG state**. Added regression asserting corrupted cost counters cannot alter RNGs, hypotheses or replay state, and dtype-conflict rejection. CODED; full checkout tests pending.

## Independent neural VBS candidate selection and change-probability replay

- Expanded the learner's trace to retain candidate ELBOs, previously selected hypothesis scores, all candidate conditional scores, source-pruner selected candidate indices, final beam scores and last jump indicators. The standalone validator independently reconstructs EVERY source stay/jump Bernoulli score and diversified beam selection, including first-step and no-branch VCL controls, and recomputes normalized mixture change probability plus the selected path history. A deliberate test rewrites a valid-looking selected index and even updates the file's reported SHA256; scientific replay still must fail. This tests the branching/selection pipeline stage, not the neural parameter ELBO derivation itself. **CODED, full checkout pytest still pending.**

## Per-minibatch neural VBS compute ledger replay

- Expanded the independent VBS auditor to derive each step's expected candidate count (initial one, then two children per parent, or stay-only when broadening=1), training optimizer/backward calls, MC training forward graphs, post-fit ELBO evidence forwards and prequential predictive forwards. The auditor checks all four cumulative trace counters at every minibatch, then checks final summary counts against replay totals. This prevents fabricated compute budgets or silently skipped hypothesis updates even when every record remains numeric and its SHA256 is updated. Added a deliberate changed-compute trace regression. CODED; full-checkout tests pending.

## Neural VBS independently audited stagewise traces, isolated CPU results

- Added source-replayable candidate ELBO, parent hypothesis, jump/stay probability, exact chosen-child index, selected posterior history and per-minibatch MC compute tracking. Standalone VBS validator derives both branching and computation from logged prior scores and frozen VBS configuration. Separate tests deliberately forge selected-child indices or MC counts and update the trace SHA256, requiring independent mathematical replay to fail. These are **CODED; entire disk-backed runner tests UNEXECUTED**.
- Separately executed source-blob-verified local CPU checks for neural VBS core and original neural selection equations (including 1080 randomized beam-source comparisons, 50 hypothesis-score comparisons, deterministic checkpoint/replay, evaluation-RNG isolation and VCL no-branch mode). This is not original-paper VBS reproduction. Full details and precise evidence limits are in `docs/VERIFICATION_EVIDENCE.md`.

## Actual data-content provenance for neural VBS

- Added `dataset_content_fingerprint`, a deterministic SHA256 over train/validation/test tensor shapes, dtypes, byte contents and split identities. Frozen manifest, both partial/final training checkpoints and completion summary must agree on this digest; replay must rehash the actually loaded dataset and refuses resume if any source image or label changed under the same name/configuration. New scientific schema version 2 deliberately rejects old unattested runs. Added synthetic mutation/resume and split/dtype/label hash regressions. CODED; full repository tests remain unexecuted.

## VBS checkpoint-attested trace-prefix recovery

- Checkpoint schema 2 now includes SHA256 of the exact committed JSONL prefix for learner evidence and evaluator-only hidden-truth traces after fsync. Resume validates each complete step-ordered prefix against both stored hashes *before* discarding any uncommitted crash suffix. Final validator independently verifies the checkpoint's own prefix hashes in addition to final-summary trace hashes. Added regression scenarios for tampered committed learner/evaluator prefixes and harmless uncommitted suffix truncation. CODED; whole-checkout integration tests remain pending.

## Crash-incomplete JSONL suffix recovery

- Fixed the prior VBS resume trap where `_truncate_trace` attempted to decode entire JSONL files, including a crash-incomplete uncommitted suffix. After checkpointed step-ordered prefixes are independently SHA256-verified, new `restore_attested_vbs_trace_prefix` atomically rewrites exactly those original bytes and discards all trailing uncommitted bytes *without parsing* them. Recovery still rejects any committed-prefix change. Added malformed half-written learner and evaluator suffix regression. CODED; whole-checkout integration tests pending.

## Neural VBS model identity honesty gate

- Config validation now refuses original-author BGD architectures and legacy-Xavier initialization identities for the isolated PyTorch VBS runner, because it actually constructs only `MNISTMLP` with PyTorch default initialization. This prevents experimental output/metadata from falsely claiming a historical architecture or initialization it did not execute. Added explicit negative regression tests. CODED; full checkout execution pending.

## Independently verified data and crash-recovery integrity module

- Extracted VBS dataset byte fingerprinting, JSONL committed-prefix checks, and crash suffix atomic recovery to standalone `vbs_artifact_integrity.py`. The VBS runner imports this exact helper rather than embedding duplicate logic. Added ten deterministic CPU pytest assertions on data split/dtype changes, global RNG preservation, corrupted/incomplete committed JSONL, hash failures and safe atomic cleanup. All ten tests passed locally before the GitHub push. Full VBS experiment integration remains unverified.

## Standalone VBS preflight includes executed integrity tests

- Both synthetic smoke and real-MNIST pilot entrypoints now run the source-identical, locally passing `tests/test_vbs_artifact_integrity.py` before starting training. Reverified on current main that its source and test Git blob SHAs match the locally executed files (10/10 tests passed). GitHub CI still allocates zero runner milliseconds and no test steps; it is not an executable full-suite result.

## Final VBS posterior/heldout summary audit

- Implemented independent `audit_final_vbs_artifacts` and wired it into `validate_vbs_experiment`: saved final hypotheses, evidence scores/decision paths, last-row mixture change probability, summary beam identity and mean prequential loss must agree; held-out domain order, metric domains, example counts, split identity and per-domain Monte Carlo evaluation costs must be plausible and consistent with saved compute. Nine isolated tests passed; full end-to-end run and independent held-out re-evaluation remain unverified.

## Opt-in independent heldout prediction replay

- A completed VBS checkpoint now stores the distinct pre-heldout evaluation RNG state and resolved execution device. `vbs-validate --replay-heldout --data-root data` reopens the original dataset with no download, rehashes its actual train/validation/test bytes, rebuilds the same per-domain evaluation examples, restores the final hypothesis beam plus *pre*-evaluation MC RNG, recomputes domain predictions, checks recorded accuracies/NLL and counts, and confirms the MC generator finishes in the saved final state. This detects plausible fabricated heldout metrics that pass structural checks. Device mismatches fail closed. Two end-to-end synthetic regression tests are added but remain unexecuted in a complete checkout. The 10 isolated numerical/summary audit tests pass in the temporary runtime; exact-source verification of the new added replay comparison is pending.

## Exact-source isolated final-state audit and opt-in replay preflight

- Updated VBS smoke and MNIST pilot scripts to require `vbs-validate --replay-heldout` and the independently tested final-state audit. Confirmed exact upstream Git blob identities of `vbs_result_audit.py` and `tests/test_vbs_result_audit.py` match the isolated Python files; **10/10 tests passed** locally. Removed global random-seed mutation from post-hoc heldout replay and permitted explicit CUDA device IDs for provenance checks. The full disk-backed replay and GPU real-data evaluation are still pending.

## P0 scientific-integrity fixes after repository re-audit (2026-11-13)

- Passive detector scoring uses the actual scenario schedule, not a balanced-only assumption; it verifies the source run and preserves prior-step gradient causality. CODED; full-checkout tests pending.
- Adaptation delays now censor at the next transition, correct one-based onset, and report pre-existing target competence separately from recovery. CODED, not empirically assessed.
- Retention and seen-domain accuracy use first-exposure chronology rather than numeric domain index, especially important for stationary and recurrent stress streams. CODED.
- One shared evaluator checkpoint specification is used by training and run auditing; missing midstream evaluations are rejected. CODED.
- Artifact audit now cross-checks finite Brier/ECE/NLL/accuracies and recomputes summary means and retention. CODED.
- Old EMA detector calibration explicitly discloses that its source is the TRAINING-stream prequential trace. Its validation split flag describes independent periodic EVALUATIONS, not example-disjoint detector calibration; the confirmatory CUSUM program remains separate. CODED.
- These implementations have been pushed to main, but full checkout tests, CUDA and scientific experiments remain unexecuted here because container network cannot resolve github.com and GitHub Actions does not expose executed steps.

## P0 follow-up: calibration and report identity (2026-11-13)

- Independent stationary reference calibration binds to training/validation split RNG seed, transformation RNG, model, optimizer specification, full run manifest/evaluation hashes and source fingerprint. Frozen calibration artifacts are atomically published and never overwritten silently. CODED; integrated validation runs pending.
- Evaluator-only adaptation target values and SHA256 are pinned to the training manifest, checkpoint and final summary. Resuming with different target values is prohibited. Final adaptation metrics are rederived from stored frozen values. CODED; end-to-end test pending.
- Scientific audit independently reconstructs per-step nominal drift rate and expected source/rotation annotations from the declared stream, plus detection metrics, stable false alarms, recurrence metrics and rate correlations. CODED; end-to-end test pending.
- Standard CLI exploratory run and ensure-run now default to the validation split; historical and confirmatory primary scripts select test explicitly.
- Standalone exact-source tests: 19/19 target/frozen-artifact tests PASSED, and 4/4 evaluator-schedule tests PASSED, on Python 3.13 CPU. Neither substitutes for complete checkout tests.

## Additional implementation commits: research-protocol foundations (2026-11-13)

- Added three versioned scientific/run/artifact identities independent of output
  locations, while preserving legacy RunConfig.digest: 6a0e93f.
- Added exact per-split tensor SHA256, persisted in the BGD main trainer's
  manifest/checkpoint/summary and checked before resume: 9ec2695.
- Added fixed-H and custom recurring-visit schedules with CLI support:
  3c7da5f; these are NOT balanced-exposure conditions.
- Added dedicated ramp, fixed-H, recurrence and transient study planners:
  d05c942. Gaussian rate–magnitude plans were added in a1cfbe5.
- Added checkpoint-committed ordered JSONL prefix SHA256 checks and atomic
  truncation of uncommitted suffixes before resume: 5916828.
- Added machine-readable 181-step roadmap statuses: 94b2463.
- Added complete-file trace SHA256 audit in manifest and summary: cf8c208.
- Added expected-method and whole-grid experiment completion checks:
  728bcf9, 4dcafc8.
- Implemented a Gaussian joint-classification benchmark with analytic joint
  population KL/TV, finite seeded pools and full ordinary training integration:
  960dec9. The exact formulas are NOT empirical image-marginal TV claims.

All newly introduced tests have been committed but have NOT been executed as a
full repository checkout in this session. GitHub Actions continues returning
failed runs without useful executed test-step logs. Do not mark these source
changes full-stack-verified, CUDA-verified or scientifically validated.

## CIFAR and detector-ablation source implementations (2026-11-13)

- Added CIFAR-10 loader, five deterministic appearance shifts, small CNN
  with task-free ten-class output and offline fixture tests (da4b6bb).
- Added full CIFAR appearance/rate/severity exploratory study planner and
  source configuration (74d6075). No real CIFAR training outcomes or
  original-author CNN reproduction have been established.
- Added seven distinct CUSUM signal-subset *stationary source planners*
  using disabled-diffusion original BGD; threshold selection/audit remain
  separate stages to execute (49c94f9).
- CI preflight now defines planning and completeness checks for Gaussian
  and detector-ablation manifests. GitHub runners still have not supplied
  complete verified execution evidence; do not mark any experiment executed.

## Implementation continuation: explicit controls and experiment readiness (2026-11-14)

- `bc9507b`: added a true null detector for plain BGD; no gradient
  conflict/posterior-KL detector processing, with a checkpointable step cursor.
  The BGD posterior update equations are unchanged.
- `5a7d177`: added paired original BGD, passive EMA and calibrated passive
  CUSUM control planners; no diffusion in any of these control methods.
- `56c7c24`: added independent final held-out replay using the final
  checkpoint, pre-evaluation Monte Carlo RNG, original dataset bytes and
  per-domain metric recomputation. Source code exists; complete GPU replay
  and numerical test evidence remain outstanding.
- `f1d5b8b`, `aa68ca8`: four separately named exploratory gate algorithms
  (power/inverse/threshold/tensorwise) and mathematical tests. The original
  proposal-selective gate is frozen unchanged.
- `59ae965`: generated explicit gate-shape, gate-floor, diffusion-strength,
  gate-power and gate-threshold experiments with frozen-CUSUM requirements.
- `069d675`: implemented per-domain explicit rotation angles and rate by
  magnitude planning.
- `5a83b75`: added hardware-free full-plan schedule, source exposure,
  transition and evaluator-checkpoint preflight.
- `f3cbd1c`: fixed continuous-rotation evaluator truth in balanced streams:
  it now uses physical angular change, not source-ID mixture-TV.
- `ef9afae`, `2022a94`, `8195de9`, `5749ec3`: implemented and tested
  a detector-only pairing dimension in suite auditing, separate from the
  legacy diffusion-policy pairing dimension.
- `96a3000`: updated ordered implementation evidence for these capabilities.

All of these status changes remain `coded_unverified`: the complete
checkout/CI, historical-paper parity, real-data execution, and GPU validation
have not passed in this session. GitHub Actions has reported failures with
no useful executed test-step evidence, so source commits must not be
interpreted as tested or scientifically validated.

## Additional implementation continuation (2026-11-14): CUSUM persistence and resource gates

- `597ad34`, `f0717ee`, `2ffc946`: introduced explicit CUSUM
  instantaneous-evidence mode and placed its boolean in the frozen stationary
  calibration policy. The default cumulative CUSUM calculation is unchanged.
- `a01aa1f`, `73bfa92`: added numerical regression tests and mathematical
  documentation for persistent versus one-minibatch detection.
- `f282442`, `3d1d395`, `1c0108`, `cfb4164`: implemented independent
  normalizer/threshold/audit SOURCE plan generation for persistent and
  instantaneous variants, with CLI, tests and documentation. These are
  planning artifacts, not completed calibration or audit evidence.
- `9f86e46`, `1071e8f`, `50ad4f3`, `1ce25c7`: added conservative
  FP32 parameter/state lower-bound and FOO-VB covariance-factor estimates to
  hardware-free preflight. These estimates exclude runtime activations,
  gradients, temporary matrices and allocator overhead.
- `ff0fe15`, `abd5e07`: extended CI planning/preflight declarations.
- `a27e570`: marked implemented detector variants as `coded_unverified` in
  the 181-step registry, not as scientifically demonstrated.
- `76b9f27`: updated top-level usage instructions.

**Verification boundary:** Neither the complete repository pytest suite
nor actual GPU/research training has been independently verified in this
session. The GitHub Actions runs report failed status without usable test
steps/logs. Do not promote `coded_unverified` to parity-verified or
hardware-verified without the missing execution evidence.

## Rare-drift rate diagnostics and confirmatory plan gate (2026-11-14)

Source implementations committed directly to main:

- `drift_rate_diagnostics.py` and focused regression tests: rare-change prevalence, tie-aware average precision, stationary proxy mean, change-only correlation, and a declared signed lead/lag correlation grid. Best lag is exploratory, never a learned detector threshold.
- Trainer, scientific validator, aggregate/paired inference and plotting now record these evaluator-only rate measurements, including separately named exact Gaussian joint-TV rate diagnostics when analytically available.
- `stagewise_diagnostics.py` now diagnoses rate ranking versus random-prevalence baseline and lag anomalies. User-declared AP thresholds report acceptance failures without retuning or excluding the model.
- `analysis_plan_gate.py` and tests enforce frozen plan SHA, CSV SHA, explicit expected jobs/strata, exact job identity coverage, heldout test split and full-run artifact audit before treating paired multi-hypothesis analysis as confirmatory. CSV-only results are explicitly exploratory.
- `aggregate()` now freezes plan SHA, CSV SHA and planned job count into its audit record. The `analyze-paired-multitest --confirmatory-plan` CLI checks these before inferential reporting.
- `docs/RATE_RESPONSE_DIAGNOSTICS.md` and `docs/CONFIRMATORY_PLAN_GATE.md` document the scientific definitions, commands and limitations.

**Evidence state: CODED, REGRESSION TESTS WRITTEN; NOT FULL-CHECKOUT VERIFIED.** This environment still cannot directly clone the GitHub repository due DNS resolution, and GitHub Actions is reporting failures without usable executed test logs. No full repository pytest, validated CUDA run or scientific performance result was produced by this pass.

Mandatory next execution gate:

~~~bash
python -m pip install -e ".[test,stats,plot]"
python -m pytest -q tests/test_drift_rate_diagnostics.py tests/test_drift_rate_e2e.py
python -m pytest -q tests/test_stagewise_diagnostics.py tests/test_analysis_plan_gate.py
python -m pytest -q
bash scripts/run_source_first_pipeline.sh verify
~~~

Promote source features to VERIFIED only after full execution actually succeeds. Promote to EXECUTED only after actual calibrated scientific jobs pass their integrity checks.

## Further source implementations (2026-11-14): research closure extensions

New source commits have been pushed to the default `main` branch, without
branches or pull requests. No scientific hardware jobs were executed.

- `a60b271`, `c3122f7`, `cbdec6f`, `b82c59e`, `dbf3b3d`:
  source-first dependency-aware research pipeline, immutable transitive
  receipts, fail-closed 300-job matrix gates, tests and runbook.
- `d00511d`, `4f34ea6`, `dd84e7e`, `335c776`:
  frozen-policy CUSUM drift intervention matrices with identity-safe
  rate/severity/seed/method pairing. Independently frozen detector
  calibration is mandatory for each variant.
- `1790413`, `a47ea66`, `c4700ea`, `b226ea9`:
  exact or Monte Carlo paired sign-flip inference, seed-resampling
  bootstrap intervals and BH/Holm multiple-testing corrections. With
  only five independent paired seeds the smallest possible exact
  two-sided sign-flip p-value is 0.0625.
- `dcf4e13`, `3be444e`, `195f01d`:
  FOO-VB full-factor preallocation guards and offline feasibility
  detection for oversized matrix-normal workloads.
- `26f9249`, `3903d0e`, `6da10d8`, `fc7f7d3`:
  stationary-noise negative-control scenario with private checkpointed
  input RNG, source truth unchanged and corresponding study planner.
- `e6deb48`, `3bdf4fc`, `0fde2fc`, `d90e4d4`:
  stage-by-stage validated run diagnostics, complete-suite acceptance
  and mandatory diagnostic receipt before confirmatory aggregation.
- `99afd67`, `1f23937`, `1847581`:
  bounded Bayesian predictive-reset run-length passive detector.
  This is experimental, not paper-author BOCPD reproduction.
- `674fba0`, `f7ad71a`, `ecf3691`, `04002e6`:
  validation-only Page–Hinkley, ADWIN and Bayesian alarm-threshold
  selection and independent no-retuning stationary audit pipeline.
- `b011f7e`, `a72f4af`, `a6a67d7`, `d9bdf7f`:
  reproducible Python/package/CUDA/GPU runtime provenance reports
  linked to research-stage evidence.
- `0c67196`, `0cf2b53`, `251ada9`, `8ddaab5`:
  draft/strict scientific evidence inventory, source/reference result
  SHA256 records and publication handoff bundle generation.
- `794f3eb`: 181-step tracker now identifies 53 committed
  `coded_unverified` items and 128 requiring further audit/implementation.

**Outstanding verification and code work:** This is NOT full implementation
of every planned model/baseline/experiment, nor an executed or verified
300-job primary study. Main gaps include upstream numerical/paper parity,
full VBS/FOO-VB fair comparisons, complete detector and diffusion
ablation families, unified GPU-aware parallel orchestration, broader
statistical modeling, and exhaustive regression testing. GitHub Actions
still reports failing runs without usable Python test-step logs in this
session. Code-level and empirical status must remain separate.

## Continuation: independent experiment accounting and RQ1/RQ2 analysis (2026-11-14)

The following code was pushed directly to `main` as distinct,
documented source changes, without creating branches/PRs or launching
scientific GPU jobs:

- `9c33ef8`, `b3c4774`, `abe791e`: evaluator-only exact
  base/sample-domain reuse counters; checkpointed counters restored with
  stream state. No source metadata is passed into model training.
- `2880731`, `1a42cf0`, `768d948`, `111b311`: independent
  reconstruction of exposure/reuse totals and per-domain arithmetic,
  and eight exposure-focused test functions.
- `e377e99`, `e16fb9f`, `378b671`: independent metric consistency
  recomputation using heldout and prequential traces, including alarm
  matching, false alarms, recurrence, retention and drift-rate metrics,
  with six focused test functions.
- `a8d2b95`, `66e8126`: fix Q-accounting tolerance for tiny injected
  process noise, with an adversarial numerical regression test.
- `180a5b7`, `903d957`, `9e16074`: 4 switch-frequency levels by
  3 transition-duration levels under a fixed, explicitly confounded
  horizon; planner tests and full provenance/runbook.
- `379e2b1`, `5556069`, `5f66deb`: read-only detector operating
  curves and prespecified onset-tolerance sensitivity, with causal
  per-update signal checks and unit tests.
- `a18851e`, `d0957b5`, `83ee435`, `f40944c`: optional
  seed-random-intercept hierarchical RQ1 inference, convergence
  gating, factorial coverage validation, and hypothesis multiplicity
  handling. Requires the `stats` dependency group.
- `ada9026`: formal tracker recorded 66
  `coded_unverified` entries and 115 further audit/implementation
  entries. This is a source-code status count, **not** a verified
  experiment or scientifically completed milestone count.

The specific direct-commit source changes above DO NOT imply passing
repository-wide unit tests, original-author paper parity, trained
benchmarks, test-set results or scientific novelty. Github Actions
still reports failure without useful individual step/log diagnostics
via the connected API. The full suite, all external baseline
comparison suites, required source-reproduction checks, independent
calibration and confirmatory hardware experiments remain incomplete.

The changed exposure checkpoint schema and new source identity
intentionally refuse silent resume of old unfinished experiments
from a different implementation. New verified full-suite runs must
be started from the source-frozen new configuration; old outputs
must remain preserved with their original source fingerprint.

## Statistical feasibility of five-seed confirmatory sign-flip designs (2026-11-14)

**IMPORTANT: DOCUMENTED MATHEMATICAL DESIGN LIMITATION.** The five-seed primary proposal matrix (300 execution jobs, 75 seed-level method pairing cells) produces 15 distinct rate/severity conditions and 30 hypotheses for one control-vs-treatment contrast with two outcomes. The exact two-sided paired sign-flip test has p>=2/32=0.0625 even when all five effects align. Therefore nominal p<=0.05 is unattainable, and Holm/BH adjustment cannot make it attainable. For the 30-hypothesis family, at least 11 paired seeds would be needed to permit even the first Holm rejection (necessary, not sufficient). For all three proposal treatments across both outcomes and all 15 conditions, the family contains 90 hypotheses and needs at least 12 paired seeds for the same minimum possible Holm rejection. A five-seed result may remain useful for pilot effect-size estimates, protocol verification and exploratory outcomes; it must never be described as proving p<0.05 under the exact test.

**Code implemented:**

- `signflip_resolution.py`: robust pre-run p-value resolution and Holm lower-bound audit; 6 exact-source local CPU tests passed; GitHub blobs independently matched.
- `paired_multitest.py`: full-family mathematical resolution report, conservative MC p floor, multi-treatment inference that re-adjusts all treatment × metric × condition tests together rather than three separate p-value families.
- `cli.py`: `signflip-resolution --paired-seeds N --hypotheses M [--strict-holm]` and `analyze-paired-multitest --treatments method1,method2,...`.
- `scripts/run_source_first_pipeline.sh`: primary mode preflights before heavy execution; `RESOLUTION_HYPOTHESES=30` (default single primary contrast) or `RESOLUTION_HYPOTHESES=90` (all three treatments); `STRICT_HOLM_FEASIBILITY=1` opt-in fail-fast.
- Regression tests for standalone feasibility, CLI, MC floor, 30-/90-hypothesis families, and incomplete multi-method results; detailed documentation in `docs/SIGNFLIP_RESOLUTION_AND_POWER.md`.

**Scientific protocol change NOT made:** The frozen confirmatory seeds 41–45, workloads and hypotheses have NOT been silently altered. If a statistically powered exact-test campaign is required, formally re-register and validate the expanded seed set, family, variance assumptions and computational budget **before observing confirmatory results**. An 11-seed full four-method matrix would have 660 training jobs; a 12-seed matrix would have 720. Statistical power is not guaranteed at either lower bound.

**Verification status:** 6/6 exact-source isolated sign-flip resolution tests PASSED; inference/CLI/shell integration tests authored but not whole-checkout verified; GitHub Actions continues failing before any usable executed job steps. No GPU training or final experimental outcomes were produced in this pass.

## Source-first implementation continuation (2026-11-14; no training evidence)

Additional commits directly to `main` without branches/PRs:

- `7faac1c`, `4f0e83f`, `7a4e30a`, `e89ea8c`: derive exact
  MNIST, CIFAR, Gaussian and synthetic training-pool sizes from public
  dataset/source contracts, not a self-reported run summary; reject
  inflated pool cardinality.
- `46ed64a`, `69f383c`: atomically validate ALL BGD optimizer
  posterior/state fields before applying checkpoint contents, return
  independent tensor snapshots and test corrupt checkpoint refusal
  on both independent and unmodified original-author adapter backends.
- `aee47ab`, `9f6e9fc`, `9b4597b`: CPU-compatible sequential
  pinned-original versus independent BGD numerical-parity harness
  across repeated updates and Monte Carlo draws with strict all-tensor
  tolerance checks; source hashes and per-step discrepancies saved.
- `7b283c8`, `0e9dc2e`, `a05cd6e`, `993122c`,
  `5459f65`, `2950a70`: deduplicated dataset staging,
  source-plan-split receipt checks, exact train/validation/test counts,
  and offline synthetic regression tests. Model training still rehashes
  actual source dataset bytes independently.
- `f294534`, `5b9e7fc`, `98b812e`: connect complete
  source-first GPU pipeline to dataset staging and validated
  parent-controlled job dispatch with distinct predeclared GPU slots.
- `94665f5`, `be883fa`: a zero child exit code cannot masquerade
  as scientifically valid; the parent independently runs
  `validate_run` and checks the exact plan config/source fingerprint.
- `beb2fb2`, `703b34b`: exact-byte, idempotent, create-only
  frozen job plan ledger (conflicting attempted overwrites fail).
- `0b899d0`, `fe3b99a`, `5bbf4c4`, `893572a`:
  streamed final training-checkpoint SHA256/byte-size evidence in
  both complete manifest and summary; run validation rejects tampering,
  deletion and truncation. A tiny end-to-end synthetic test was
  added to exercise this full sequence.
- `f485e99`: record CI-execution diagnostics and exact CPU test
  runbooks without alleging that GitHub Actions ever started pytest.

The 181-step tracker currently records **74 coded-but-unverified** steps
and **107 still requiring audit/additional implementation**. This is
a conservative implementation inventory, not 74 fully implemented
and verified research requirements.

**Outstanding work:** External baseline fidelity/comparison suites,
complete RQ2-RQ4 intervention studies, comprehensive runbook/test
coverage, reproducible GPU evaluation, paper-level statistics and
publication-ready experimental results. Crucially, the connected
Actions API reports failures within seconds, with empty step
information and unavailable log blobs, so no fresh full-checkout
pytest/CPU acceptance or GPU experiment pass can be claimed.

The modified source and checkpoint identities intentionally refuse
silent reuse of artifacts from prior incompatible source revisions.

## 2026-11-14 continuation: full nominal design and RQ4 transient recovery

The following additional source capabilities have been committed to
`main` without PRs or branches:

- `b11dc2e`, `f56045e`, `a4a2bc7`, `0133bbd`,
  `542589c`, `11ae43c`, `a398b96`, `c894d34`:
  complete per-minibatch source schedule and evaluator-only true-rate
  fingerprint, seed/method deduplication, historical multinomial
  expected-exposure handling, create-only freeze/verify receipts,
  and bounded parallel GPU enforcement.
- `006900e`, `c746f5e`, `09eebb1`, `aaf74eb`,
  `985a74f`, `51dc0b2`, `899dd90`, `2ba8bc9`:
  independent exact R x severity x seed x method factorial audit,
  fixed complete-cell refusal, one normalized protocol ID,
  paired RNG checks and source-bound repeat-safe audit evidence.
- `8c0d80d`, `bd73c36`, `ad8973b`, `fb52bce`,
  `4fc7eab`, `0a40d49`, `76e1fa4`, `a017264`:
  evaluator-only pulse damage and home-domain recovery outcomes,
  pre-return proficiency, censoring semantics, source-trace
  revalidation, 18-condition RQ4 experimental design and tests.
- `3200ce8`, `a68ec0f`: analytic golden equations for
  original BGD mean/std updates and exact VG-BGD gate/cap behavior.
- `41f0e94`, `f202401`: implementation-status tracker now
  recognizes 78 entries with committed-but-unverified code; 103
  items remain to audit or implement further.

**Integration boundary:** None of these source commits is proof of
passing full-checkout tests or completed hardware experiments.
GitHub Actions is currently reporting failed runs that appear to
terminate before useful step logs become available through the
connected API. Source-first training, parity checks, full CUDA runs,
original-paper reproduction, all ablations, held-out results,
effect sizes and publication claims are not certified in this chat.

The next execution verification is to run the pinned source integrity,
complete Python tests, source parity and synthetic smoke suite on a
working clone, inspect exact failing tests if any, then finish frozen
calibration and perform GPU pilot/confirmatory experiments.

## Continued systematic implementation pass — 2026-11-14

This implementation increment continued the 181-step roadmap directly
on `main`, without PRs/branches or source-history rewrites.

### Substantial code completed, tests written, execution unverified

**Original author BGD inference (task 18).**
New `historical_inference.py` and CLI
`audit-historical-inference` separately implement the exact
decision-rule semantics of the five 2019 inference modes. Tests
demonstrate that averaged per-draw accuracy, majority voting and
softmax aggregation are distinct. The mode evaluator restores
posterior mean parameters and uses independent repeatable RNGs.
Documentation: `docs/HISTORICAL_INFERENCE.md`.

**Generalized pulse/recurrence analysis (task 32).**
`multi_excursion_recovery_metrics` processes multiple completed
home→away→home events without awarding recovery from a later
excursion to an earlier event. The source study planner now emits
24 multi-pulse configurations (192 runs with 2 seeds×4 methods).
The summary, independent metric validator, aggregate schema and
focused unit tests were updated. Documentation:
`docs/MULTI_PULSE_RECOVERY.md`.

**Detector causality and learner isolation (tasks 149 and 151).**
Focused tests now challenge the future-invariance of both EMA and
three-signal CUSUM, require lagged posterior-KL evidence, exercise
deterministic state replay and confirm that learner-facing batches
have no source-domain or event labels.

**Exact requirement-to-test coverage (task 147).**
A traceability inventory now contains every roadmap item 1–181,
with source/test/document candidates obtained from exact recorded
task-commit changes. One invalid original task-33 commit SHA was
discovered and corrected against GitHub source history to
`3903d0e71accbaba49017f2abda593702f6e58e9`.
An executable `audit-requirements` command checks IDs, statuses,
source commits, mapped file existence and path safety, and reports
all unresolved evidence gaps. The source-first acceptance script
runs its non-strict structural check. Strict completion remains
blocked while tasks are unresolved, intentionally.

**Causal process-Q timing ablations (task 79).**
`TemporalVolatilityGate` implements identity, EMA, exact delay,
hysteresis and finite burst as separately labeled causal scalar
time-filtering controls. The original BGD update, original
proposal-selective parameter gate, and default identity behavior
remain unchanged. Gate state is checkpointed, restores
deterministically, is logged with every prequential observation,
and is independently replayed in the run validator.
`gate_study_planner.py` now supports a 30-job exploratory
temporal study. See `docs/TEMPORAL_Q_ABLATIONS.md`.

The task tracker now lists **84 coded/unverified**, **97 needs audit
or implementation**, and zero fully checkout/hardware-verified items.

### Explicit scientific boundaries

The historical inference evaluator is not a bitwise 2019 training
reproduction. New temporal process-Q variants require separately
frozen validation calibrations and actual matched-Q budgets before
any fair causal comparison. Repeated pulse results require actual
held-out experiments and independent seed-level analysis.

GitHub-hosted workflow runs still report failures without usable
executed test-step evidence through the available connection. The
complete Python checkout, new source tests, source-author replay,
CUDA execution, paper benchmarks and publication claims are
not certified by these commits. The source-first run remains the
mandatory acceptance gate:

```bash
python -m pip install -e ".[test,stats,plot]"
bash scripts/run_source_first_pipeline.sh verify
```

Only after actual success should any status be promoted beyond
`coded_unverified`.
