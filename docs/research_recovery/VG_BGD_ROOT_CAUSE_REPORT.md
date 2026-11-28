# VG-BGD root-cause investigation status

This is an evidence ledger, not a causal conclusion. The source and v5 raw traces support a descriptive NLL-retention tradeoff. They do not identify the mechanism that causes it.

| Hypothesis | Basis | Current evidence | Required intervention | Status |
|---|---|---|---|---|
| Self-reinforcing uncertainty inflation | Q raises posterior variance and the selective gate uses posterior variance | V5 summaries include posterior/gate summaries, but primary checkpoints are absent and no intervention isolates feedback | Re-run paired traces with diffusion disabled, frozen gate reference, and parameterwise Q diagnostics; retain checkpoint state | UNRESOLVED |
| Uncertainty differs from historical importance | Posterior variance may not rank retention-sensitive parameters | No independent historical gradient-sensitivity analysis yet | Retrospective evaluator-only importance analysis; deployable importance must use lawful past training data only | UNRESOLVED |
| Gradient interference | Current-stream mean updates may damage old domains | No parameter/layer interference intervention reported | Save gradients and updates, compare evaluator-only per-domain sensitivity and matched no-Q streams | UNRESOLVED |
| Detector feedback | Adaptation may alter surprise/KL/conflict and sustain its own activation | Detector fits and closed-loop audit establish operating evidence only, not causal attribution | Replay identical environment with passive detector and Q disabled; compare signal and outcome trajectories | UNRESOLVED |
| Harmful Q timing | Equal total Q can have different temporal placement | Matched total-Q ratios are near one; trajectory-level causal comparison absent | Align Q with transition, dwell, recovery, and recurrence windows using independent streams | UNRESOLVED |
| Excess cumulative Q | Repeated small Q may accumulate | V5 Q total and posterior summaries exist; no budget intervention or checkpoint replay | Compare bounded-Q and matched total-Q controls across seeds | UNRESOLVED |
| Detector miscalibration | Normalization, threshold, persistence, or decay may be unsuitable | V5 stationary and closed-loop audit traces pass their recorded gates; no generalization claim | Independent B128 calibration and validation across conditions | UNRESOLVED |
| Metric or protocol error | Evaluation windows, source scaling, or exposure could confound outcomes | All 12 v5 runs pass current trace and metric checks except checkpoint presence | Recover checkpoints if possible; run B128 factorial with complete matched plans | No detected trace-metric defect in v5; replay limit remains |

Current confidence: high that v5 exhibits the recorded one-seed tradeoff; low regarding its causal explanation. Do not introduce a new adaptation mechanism until diagnostic interventions isolate a failure mode.


## New intervention evidence: calibration failure

The detector calibration pipeline itself encountered a numerical instability in the source-original BGD control. In `proposal_stationary_audit_9707`, B=128 and summed gradients, diffusion mode was none and detector `enabled=false`. The per-parameter posterior KL trace escalated from 0.5888 at step 12 to 6,791.8 at step 13, 31,876 at step 14, 1.33 million at step 15, and 5.69e27 at step 16; prequential surprise became nonfinite at step 17. Thus detector feedback and injected diffusion are not necessary for this failure. This is direct evidence against blaming that failure on the VG-BGD loop. It does not yet establish the underlying cause (batch scaling, data order, optimizer state dynamics, or another numerical issue). The formal gate correctly stopped.

The exact seed/config replay, eta-scale checks, initial-std factorial, and five-seed initial-std replication are complete. A crossed learner-RNG by stream-RNG experiment is now in progress. All are exploratory diagnostics, not a repaired baseline or primary experiment. The registered gate remains failed, and no main-stage result can be reported until the unchanged registered calibration checks pass.


### Controlled calibration diagnostics (2026-11-24)

An exact fresh replay of seed 9707 produced the same failure at step 17. The first 17 lines of both `prequential.jsonl` and `environment_truth.jsonl` have identical SHA-256 digests to the original failed run, confirming deterministic repetition for this hardware/software/configuration. A single-factor diagnostic with only `bgd.mean_eta` changed from 1 to 1/128 completed and validated all 1,000 stationary steps, with mean prequential NLL 0.98354, accuracy 0.73304, final domain-0 accuracy 0.854, and final all-domain accuracy 0.2462 (domains 1-4 were intentionally unseen). This supports batch-scale/update-size sensitivity as a likely cause of this seed’s divergence.

This is not a repair approval: the eta-modified run is diagnostic, differs from the registered candidate, and has one seed and stationary data only. The official B128 source-original config remains at mean_eta=1, and calibration remains blocked because its independent detector audit did not pass.


The eta=1 setting itself is reported in the original BGD paper for continuous permuted-MNIST (B=128, σ_init=.06, two hidden layers of width 200), but those reported runs use a specified stream/task setting and three paper seeds. The current failure occurred in a stationary detector audit with seed 9707. Therefore this event shows instability in this repository’s audit realization, not a refutation of the paper’s setting. A changed eta cannot silently replace either the paper configuration or the registered proposal.


A second scale point at η=0.1 (the setting found in historical B512 v5 manifests) also diverged for the same B128 audit seed, reaching per-parameter posterior KL 5.53e28 at step 10 and failing before step 12. Only η=1/128 completed 1,000 steps in this small diagnostic sweep. This shows strong update-scale sensitivity in this one fixed stream, but does not establish a monotone relationship or locate a general stability boundary. The historical B512 result does not validate η=0.1 at B128 because batch size, experiment protocol, and stream differ.


## Implementation-parity evidence and scope of conclusion

The server verification ran 950 tests successfully, including `tests/test_upstream_parity.py`. The parity tests compare the independent diagonal update with the pinned original BGD backend for fixed generators and small synthetic batches, exercise a paired training loop, and verify exact checkpoint-resume behavior. Upstream integrity checks also confirmed all 23 pinned BGD source blobs. These findings reduce the likelihood of an elementary posterior-equation or adapter mismatch, but they do not prove long-horizon numerical stability for the stationary seed-9707 stream. No code correction is currently justified by the evidence.

The training path computes mean cross entropy and multiplies its gradient by batch size, matching the repository’s declared source-original summed-loss convention. In the failing B128 run, the explosion occurs with this original configuration, before detector warmup ends, with no diffusion. A smaller `mean_eta` changes the method and avoids failure at one scale; η=.1 still fails for this exact B128 sequence. The separately completed B512 v5 plan uses η=.1 but has different batch exposure and campaign conditions, so it is not a controlled comparator.


### Equal-exposure stream partition check

Using the repository’s `DomainQueue` with seed 9707 and the same 60,000-example train pool, the first twelve B128 batches and first three B512 batches contain exactly the same ordered 1,536 base-example indices (SHA-256 `9716f5df…9b129f`). The learner updates its posterior 12 times versus 3 times over that same exposure, and Monte Carlo model samples are grouped differently. This is a concrete mechanism by which batch partition can change the posterior path. It still does not isolate batch size from initial posterior scale in the historical comparison: the B512 v5 audit used σ_init=.015, while the proposal B128 audit used .06. A same-seed B128 eta-by-σ_init factorial diagnostic is complete. At seed 9707, both tested η values (1 and 0.1) failed with σ_init=.06 and both completed 1,000 steps with σ_init=.015. This single-stream intervention points to initial posterior scale as a causal contributor for this seed, but does not isolate its generality or authorize changing the registered σ_init. Evidence: `results/research_recovery/calibration_stability_factorial_20261124.json` and `_metrics_20261124.csv`.


### Sampler fidelity boundary

The B128 stationary audits use `TaskFreeStream` (`scenario="stationary"`), whose `DomainQueue` cycles through a seeded permutation without replacement. `OriginalPaperStream` is selected only for `scenario="paper_profile"`; it samples source identities with replacement and matches the paper’s continuous multinomial profile. The primary `configs/original_bgd_balanced_reference.json` omits `paper_profile`, so it also currently selects `TaskFreeStream`. Consequently, optimizer source parity is established, while data-sampler parity with the original continuous permuted-MNIST paper is not. This difference could affect stochastic gradient paths and must be reconciled against the missing proposal before calling the end-to-end protocol a reproduction. It is a protocol discrepancy, not a proven cause of the step-17 divergence.


### Seed sensitivity in the formal two-run audit

The paired official audit configurations differ only by the registered seed, training seed and transformation seed. Seed 9706 completed 1,000 steps with mean prequential NLL .25770, accuracy .92499 and zero false alarms. Seed 9707 diverged reproducibly at step 17. Thus the two-run audit gate encountered a seed/data-order-specific numerical failure; the passing seed cannot offset the failed independent run. The run-to-run evidence does not identify a code defect or a general instability rate, but it invalidates this calibration attempt.


### Multi-seed scale replication (completed 2026-11-24)

Five additional paired seeds (9708-9712) completed with all ten runs validated. Full outcomes and the interpretation limit are recorded in the section below and in `results/research_recovery/calibration_scale_replication_results_20261124.json/.csv`.


### Five-seed initial-scale replication (2026-11-24)

Five paired seeds (9708-9712) completed and validated 1,000 stationary B128 updates at both sigma_init=0.06 and 0.015, with eta=1, MC=10, summed gradients, diffusion off, and detector disabled. There were zero failures among these ten runs. For each seed, sigma_init=0.06 had lower mean prequential NLL than 0.015. Across the five runs, median NLL was 0.23177 at 0.06 and 0.29841 at 0.015; median accuracy was 0.93200 versus 0.91595. These are descriptive validation-stream outcomes only, with no significance claim.

Combined with the seed-9707 2x2 result, this indicates a seed-conditional interaction: reducing sigma_init prevented the exact seed-9707 divergence, but the five-seed replication does not support sigma_init=0.015 as a general stability fix, and it reduced prediction quality on these five streams. The registered sigma_init=0.06 protocol remains unchanged. The 9707 failure is still a real, reproducible blocker; the current evidence does not distinguish global learner RNG effects (initialization and posterior sampling) from training-stream order/transformation. A crossed 2x2 at global seed 9706/9707 by training seed 9706/9707 completed with sigma_init=0.06 and other registered B128 audit settings fixed. The 9706/9706 cell passed 1,000 steps. Changing only the global seed to 9707 while keeping training seed 9706 failed after 17 completed steps with nonfinite prequential surprise. Changing only the training seed to 9707 while keeping global seed 9706 failed after 14 completed steps with an invalid BGD posterior. The 9707/9707 cell failed after 17 completed steps. Thus either composite seed change reproduced failure in this 2x2, but the global seed combines model initialization and posterior-sampling RNG, while training_seed was paired with transformation_seed; neither factor is decomposed internally. Five paired seeds 9708-9712 passed under both initial scales, so this is seed-specific evidence, not a general failure rate. Next isolate model initialization from Monte Carlo RNG and training sample order from transformation seed.

Artifacts: `results/research_recovery/calibration_scale_replication_manifest_20261124.json`, `calibration_scale_replication_results_20261124.json/.csv`, the paired NLL figure in `calibration_scale_replication_figures_20261124/`, and the ten run directories under `results/research_recovery/calibration_diagnostics/`. The crossed design is recorded in `results/research_recovery/calibration_seed_cross_manifest_20261124.json`.


### Crossed global-learner RNG by stream-seed diagnostic (completed 2026-11-24)

This 2x2 held the registered B128 settings fixed (sigma_init=0.06, eta=1, MC=10, sum gradients, stationary stream, detector disabled, diffusion off) and crossed global learner seed {9706,9707} with training seed {9706,9707}; transformation seed was set to 100000 plus training seed.

| Global seed | Training seed | Result | Evidence |
|---:|---:|---|---|
| 9706 | 9706 | completed_validated, 1000 steps | mean prequential NLL 0.25770 |
| 9706 | 9707 | failed after 14 completed steps | `Invalid BGD posterior for parameter layer1.0.weight` |
| 9707 | 9706 | failed after 17 completed steps | `Nonfinite prequential surprise` |
| 9707 | 9707 | failed after 17 completed steps | `Nonfinite prequential surprise` |

The crossed cells show that, for these exact levels and conditions, changing either the global learner seed or the stream seed away from 9706 can reproduce numerical failure. They do not establish that the numeric seed itself is causal: the global seed controls initialization and subsequent posterior-sampling draws, while training_seed is coupled to transformation_seed and validation sampling. The separate 9708-9712 paired-scale campaign had zero failures at either scale. Therefore the strongest current conclusion is a seed-component-sensitive instability with a real reproduced official failure at 9707, not a general B128 instability and not a verified code defect.

The stream-factor 2×2 completed with global learner seed fixed at 9706. Both training_seed=9707 cells (transformation seeds 109706 and 109707) failed after 14 steps with `Invalid BGD posterior for parameter layer1.0.weight`; both training_seed=9706 cells completed and validated 1,000 steps. At each training-seed level, the transformation-seed variants had byte-identical prequential traces. The tested transformation-seed change had no observed effect; the outcome tracks the training-seed-controlled stream order in this fixed global-seed audit. Training_seed also controls queue order and within-batch permutation, so those subcomponents remain coupled. This four-cell result is still one global seed and does not estimate a general failure rate or pass the official calibration. Further isolation of model-initialization RNG and posterior Monte Carlo RNG remains outstanding.

Artifacts: `results/research_recovery/calibration_seed_cross_manifest_20261124.json`, corrected derived table `calibration_seed_cross_results_20261124_v2.json/.csv`, and four crossed run directories under `results/research_recovery/calibration_diagnostics/`. The initial v1 analyzer output is retained; v2 adds the `last_completed_steps` field from each failure record because the failures do not contain an explicit `failure_step`.


### Stream-seed decomposition completed (2026-11-24)

To split the coupled stream factor from the prior 2x2, global seed is fixed at 9706 and the two new cells independently toggle training_seed and transformation_seed around the passing 9706/9706/109706 baseline. This determines whether the failure observed for stream seed 9707 tracks example order or the transformation seed in this one stationary audit. It is diagnostic only. Configs, runner, and hashes are listed in `results/research_recovery/calibration_stream_factor_split_manifest_20261124.json`; tmux session `bgd-stream-factor-split-20261124`.


The split produced one failure and one pass: global=9706, training=9707, transform=109706 failed at 14 steps; global=9706, training=9706, transform=109707 completed 1,000 steps and validated. The failure signature was `Invalid BGD posterior for parameter layer1.0.weight`. The two-cell result supports a training-order-side association in this exact stationary audit but does not establish general causality or a stability rate. Full derived records are in `results/research_recovery/calibration_stream_factor_split_results_20261124.json/.csv`.


### Stream-factor 2×2 completion (2026-11-24)

The full table and trace hashes are in `results/research_recovery/calibration_stream_factorial_results_20261124.json/.csv`; the additional train=9707/transform=109707 run has its own config and manifest. Across the two tested transform seeds, train=9706 passes at 1,000 steps and train=9707 fails at step 14 with the same posterior error. The outcome supports a stream-order association under fixed global seed 9706. Since `TaskFreeStream` derives domain queue order and its within-batch mixing RNG from `training_seed`, this experiment does not distinguish those two effects. It also does not separate initialization from posterior Monte Carlo draws governed by the global seed. Official calibration remains failed.


### Initialization versus posterior RNG factorial (2026-11-24)

An instrumented diagnostic held `training_seed=9706`, transformation seed 109706, and all registered B128 BGD settings fixed while independently setting model initialization and explicit posterior/prediction/evaluation generators to seeds 9706 or 9707. The run wrapper seeds Torch immediately around original-model construction, restores the shared global RNG state afterward, and remaps the existing explicit generator offsets; it does not modify repository training code or RunConfig semantics. Three cells completed and validated (9706/9706, 9706/9707, 9707/9706); the 9707/9707 cell failed at nonfinite prequential surprise. Thus neither changed factor alone failed here, while their combination did. This is evidence of an interaction in one factorial, not a general stability rate. The first wrapper attempt failed before training in all four cells due to an undefined local in the diagnostic harness; those setup failures are preserved separately and excluded from scientific outcomes. Corrected manifest, runner, status, JSON/CSV and analyzer: `results/research_recovery/calibration_rng_component_factorial_manifest_20261124_v2.json`, `scripts/research_recovery/run_rng_component_factorial.py`, `results/research_recovery/calibration_diagnostics/rng_component_factorial_status_v2_20261124.csv`, and `scripts/research_recovery/analyze_rng_component_factorial.py`.


### Ten-stream stability factorial (2026-11-24)

The initialization-seed × posterior-generator-seed factorial was repeated across ten consecutive stream seeds (9706–9715), all with fixed transformation seed 109706 and the registered B128, σ_init=.06, η=1, MC=10, source-original summed-loss BGD, detector off, and diffusion off. Four already completed cells at training_seed=9706 were reused; 36 fresh cells were run. Of 40 total, 28 completed and validated and 12 failed numerically (9 `Nonfinite prequential surprise`, 3 `Invalid BGD posterior for parameter layer1.0.weight`). Per-stream outcomes vary: seeds 9710 and 9711 had 4/4 passes; seeds 9707, 9709, 9713, and 9714 each had 2/4 failures. Across the matrix the init/posterior pair 9706/9706 failed 6/10, while each other pair failed 2/10. These are descriptive counts on a selected consecutive-seed grid, not a population probability or a post hoc change to registered acceptance criteria. The failure is an observed source-BGD instability for some stochastic trajectories; these results do not demonstrate a code defect. Full provenance and status are in `results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json`, the results CSV/JSON, scheduler event log, worker and analysis scripts.


### Source-example order versus within-batch mix (2026-11-24)

The exact registered failing model/RNG seed 9707 was held fixed while independently setting `TaskFreeStream` queue order and within-batch mixing to 9706 or 9707. Queue seed 9706 passed validation for both mix levels; queue seed 9707 failed at the numerical path for both mix levels. For queue=9707/mix=9707, `prequential.jsonl`, `environment_truth.jsonl`, `evaluations.jsonl`, and `failure.json` are byte-identical to `results/proposal_stationary_audit_9707`; this is an exact replay. The outcome isolates the failing source-example queue order from within-batch permutation under these conditions. It does not identify a defect in the source-original BGD implementation: the failed behavior is reproduced by the registered run and the traces align exactly. Changing the sampler would change the registered stream protocol. No sampler or threshold change was made, and the formal calibration remains failed. See `results/research_recovery/calibration_stream_seed_components_manifest_20261124.json` and results JSON/CSV.


### Per-update forensic capture (2026-11-24)

A read-only wrapper captured each source-original BGD update for the queue=9707/mix=9707 failing replay and the queue=9706/mix=9707 passing control. It records MC-averaged gradient and epsilon-gradient statistics, posterior tensor ranges before/after each update, and mean deltas. Both instrumented runs reproduce their reference prequential, environment-truth and evaluation files byte-for-byte; the failing replay also reproduces `failure.json` byte-for-byte. The failing path shows escalating updates: for `layer1.0.weight`, mean-gradient RMS is 68.45 at step 13, 393.3 at step 15, and 2.93e10 at step 16. Before step 16, posterior standard-deviation max is 8.42e4 and posterior-mean max is 2.19e5. After the finite step-16 update, their maxima reach 3.09e20 and 3.19e21; the following prequential prediction is nonfinite. The queue-order-matched control completes 1,000 steps. This demonstrates numerical runaway through repeated BGD mean/variance updates under that example order, rather than a one-off trace/parser failure. It does not establish a protocol-preserving repair. Detailed per-step records and hashes: `results/research_recovery/calibration_bgd_step_forensic_manifest_20261124.json`, `calibration_bgd_step_forensic_results_20261124.json`, and `calibration_bgd_step_forensic_steps_20261124.csv`.

### Pinned upstream step comparison: common-prefix audit (2026-11-24)

The initial comparison summary marked full `environment_truth.jsonl` files unequal for the queue=9707 pair. That is expected because pinned upstream stops after 12 prequential records while the stable adapter reference has 16; comparing whole files incorrectly conflated run length with input identity. A supplemental audit now compares truth records through the shorter run: queue=9706 matches all 1,000 records, and queue=9707 matches all 12 records observed by the upstream run. Numeric traces are assessed separately and differ from the first update by floating-point rounding, as expected for the two expressions. Pinned upstream fails at its step-13 update with an invalid posterior; the stable adapter advances farther and fails at step 17. This confirms matched environment prefixes but does not attribute the underlying stream-order sensitivity to either arithmetic form. Original comparison artifacts remain preserved; corrected common-prefix evidence is in `results/research_recovery/calibration_upstream_step_prefix_audit_20261124.json` and `.csv`.

### Gradient-reduction and original-source reconciliation (2026-11-24)

A source-level audit confirms that the registered B128 failure uses the original author's stated summed-loss convention. The upstream `bgd_optimizer.py::aggregate_grads` multiplies each mean-reduced autograd gradient by `batch_size`; `training.py::bgd_train_step` supplies the batch size when `gradient_reduction="sum"`. The pinned optimizer default and `configs/original_paper_continuous_10domain.json` both use `mean_eta=1`, `std_init=0.06`, batch 128 and ten training MC samples. Thus the observed runaway is not explained by an accidental mean-versus-sum mismatch or a non-pinned optimizer step. The stable `exp(-asinh(z))` expression is algebraically equivalent to the pinned fixed-point update and improves the positive-z cancellation case; it does not prevent the stream-triggered runaway observed here, and the pinned direct expression fails earlier on the matched failing prefix.

A remaining protocol distinction is the data sampler: the current task-free `DomainQueue` shuffles a finite pool without replacement, whereas the historical author `ContinuousMultinomialSampler` samples within-source examples using its own NumPy permutation/RNG behavior. The unavailable proposal prevents confirming which exact source-example exposure/order it intended. This difference is a plausible source of sensitivity, not an established causal repair; changing it would define a separate exploratory stream and cannot pass the registered audit.

### Mechanistic reading of the BGD numerical runaway (2026-11-24)

The source equation explains the observed sequence without an implementation mismatch. For each parameter, the original scale update is `sigma_new = sigma * (sqrt(1+z^2)-z)`, with `z=sigma*E[g*epsilon]/2`; when the MC covariance term is negative, this update expands `sigma`. The original mean update then uses `eta*sigma^2*E[g]`, so scale expansion increases the effective mean-update coefficient and can create a positive feedback loop through the next sampled predictions and gradients. On the exact failing queue, instrumented layerwise maxima show posterior std rising from 0.06 at initialization to 0.087 after step 1, 0.219 after step 2, 1.128 after step 9, 99.93 after step 13, and 84,242 before step 16; posterior mean max reaches 219,061 before step 16. The step-16 mean-gradient RMS is 2.93e10 and the next prequential prediction is nonfinite. These measurements support a scale/mean runaway mechanism on this trajectory; they do not establish that the same mechanism dominates every failing stream.

A one-seed intervention reducing only `mean_eta` to 1/128 completed 1,000 updates on this stream, whereas eta=1 failed. Since eta directly scales the mean update but not the instantaneous scale equation, this is consistent with mean-feedback contributing to the runaway. It is a diagnostic intervention only: it changes the registered optimizer setting, has one stream, and cannot repair or pass the frozen calibration. The completed ten-stream paired upstream-vs-stable comparison found eight pairs that completed 1,000 updates in both implementations and two pairs that failed in both. On the two failing matched prefixes, pinned upstream failed at step 13/15 while the stable adapter failed at step 18 in both cases. This suggests the stable expression delays these two failures, but does not prevent the underlying runaway. It is descriptive evidence from one RNG pairing per stream, not a general stability estimate or a repair.


### Completed ten-stream pinned-upstream versus stable-adapter diagnostic (2026-11-24)

**Hypothesis.** The pinned upstream direct posterior-scale arithmetic might fail earlier than the stable algebraically equivalent adapter expression on otherwise matched streams.

**Theoretical justification.** Direct evaluation of the original denominator can lose precision when its terms nearly cancel. The stable expression reduces that cancellation risk, but it does not prevent the underlying BGD scale/mean dynamics from becoming unrepresentable.

**Relevant implementation.** The ten-cell frozen manifest pairs pinned upstream optimizer-step runs with stable-adapter references at the same training-stream seed, initialization seed 9707, and posterior RNG seed 9707. The analyzer verifies frozen config hashes, RNG identity, run-directory identity, trace/truth counts, and exact environment-truth common prefixes.

**Observable predictions.** If arithmetic cancellation were the only cause, stable-adapter runs should avoid failures on matched prefixes. If the stream-driven dynamics dominate, both implementations may fail, potentially at different steps.

**Supporting evidence.** All ten environment-truth prefixes matched exactly. Eight paired streams completed and validated all 1,000 updates in both implementations. For training seed 9706, upstream failed after 14 completed updates and the adapter after 17; for training seed 9707, upstream failed after 12 and the adapter after 17. Thus both implementations failed in the same two stream cells, with the adapter advancing farther.

**Counterevidence and limits.** One initialization/posterior-RNG pairing per stream is not a population estimate. Floating-point trajectories differ from the first update, so this is not a bitwise optimizer equivalence claim. The two failures could reflect distinct numerical points on the same runaway trajectory. No protocol-preserving stability repair has been demonstrated.

**Required intervention / result.** The matched ten-cell comparison was completed; results are in `results/research_recovery/calibration_pinned_upstream_rng_comparison_results_20261124.json/.csv`. It is exploratory and cannot clear the calibration gate.

**Remaining uncertainty.** General failure probability, interaction with model initialization and posterior RNG, fidelity of the intended proposal sampler, and whether a mathematically justified implementation change can preserve the registered protocol remain unresolved.

**Confidence.** Moderate that the stable arithmetic delayed failure on the two observed failing prefixes; low that it improves general long-horizon stability.

**Scientific conclusion.** The registered B128 calibration remains `FAILED_GATE`. Do not advance to pilot or primary based on this comparison.


### Two-panel stationary sampler comparison (2026-11-24)

A follow-up replaced the task-free finite shuffled queue with fresh per-minibatch source-pool permutations on a stationary single-source stream, holding B=128, summed-loss source-original BGD, eta=1, sigma_init=.06, MC=10, diffusion off, and detector off. Two 25-seed panels used fixed initialization/posterior RNG pairings 9707/9707 and 9706/9706. The first panel completed 15/25 seeds under each sampler (7 queue-only failures, 7 replacement-only failures, 8 both pass, 3 both fail). The second completed 11/25 under the finite queue and 14/25 under replacement (9 queue-only failures, 6 replacement-only failures, 5 both pass, 5 both fail). The second scheduler launched and finished all 40 fresh jobs with zero launcher errors, peak concurrency 40, and minimum sampled free VRAM 7,909 MiB.

Across the two panels, queue completed 26/50 and replacement 29/50, with 16 queue-fail/replacement-pass, 13 queue-pass/replacement-fail, 13 both-pass, and 8 both-fail outcomes. These are 50 paired cells but only 25 repeated training-stream seeds across two fixed RNG pairings, so the pooled counts are descriptive. The intervention changes seed-specific outcomes and produces a small aggregate completion difference, but it does not eliminate numerical instability and is not the registered multi-source gradual-drift audit. It therefore does not establish a protocol-preserving repair or alter the calibration gate. See the two panel manifests/results and aggregate calibration_stationary_sampler_two_rng_panels_20261124.json/.csv.

**Decision remains FAILED_GATE.** Numerical failures were scientific nonfinite-surprise/invalid-posterior outcomes, not transient process or GPU admission failures; no identical retries were launched because they would replay the frozen random trajectories rather than repair the numerical dynamics.

### Track A numerical failures reproduce the seed-9707 early instability (2026-11-24)

Seven original-BGD Track A cells exited on a nonfinite predictive surprise: five fixed-hold rates (R=0/50/200/800/3200) and two balanced conditions (R=0/3200), all with training seed 9707. Each reported `completed_steps=17`, with the last finite prequential record at step 16. The fixed-hold R=0 cell fails before any distribution change, so transition onset is not necessary for this failure. These are repeated conditions under the same seed, not seven independent seed failures. They match the already documented registered B128 seed-9707 failure signature. Preserve them as numerical outcomes; do not count them as scheduler/resource errors or retry identical random streams. Cell logs, `failure.json` records and source-original plans are retained in the Track A result directories and `campaign_execution_ledger_20261124.json`.

A later Track A failure refines the seed-specific interpretation above. Fixed-hold seed 9708 at R=0 completed its initial domain-0 dwell through step 4000, then the evaluator trace shows an abrupt switch to domain 1 at step 4001. The BGD posterior became invalid at step 4018, 17 batches after the shift. This is one cell and does not establish a general post-shift failure rate. It contrasts with the seven seed-9707 failures: the seed-9707 R=0 fixed-hold cell fails at step 17, well before its first shift. The observed failures therefore include both pre-shift seed-specific instability and a separate early post-shift instability; neither should be mislabeled as a VRAM failure or treated as an identical retry.


### Track A failure-lineage update (2026-11-26)

The 31 pre-resume Track A numerical-failure artifacts have now been reconciled across conditions. Their terminal counts remain 31 operational failures, but exact trace-prefix comparisons show five distinct seed/stream failure groups rather than 31 independent stochastic outcomes:

| Failure group | Rows | Failure point | Shared-prefix evidence | Interpretation |
|---|---:|---|---|---|
| Seed 9707, multiple stationary/transition conditions | 25 | Nonfinite predictive surprise at attempted step 17; no transition required in the R=0 fixed-hold case | All 25 first-16-row prequential prefixes share SHA-256 `e15a0f509e87f7bf73837f76b36d7ae5b8b0bd2e9cb8bd171acc8045d7a48903`; exact step-forensic replay matches the official failure | One stream-order runaway replicated across conditions; see the per-update forensic evidence above |
| Seed 9709, recurrence paths | 2 | Invalid posterior at attempted step 2,010 | First 2,009 prequential/truth rows and every saved step-2,000 checkpoint state field match; hashes and comparison are in `seed9709_duplicate_failure_trajectory_comparison_20261124.json` | Same pre-switch trajectory; abrupt domain switch begins at step 2,001 |
| Seed 9709, balanced baseline and fixed-hold | 2 | Invalid posterior at attempted step 4,012 | First 4,011 prequential rows hash to `e2a610ba11d83d9df00d60f8fc32f0c1d316eabca5d73119cc9a70053831a27b`; first 4,011 truth rows hash to `debb253d715aec3e3e03ad74d0d299f0a96ba8385107ca3c582356588aecd347` | Same stream trajectory replicated across two conditions; first domain-1 batch is step 4,001 |
| Seed 9708, fixed-hold R=0 | 1 | Invalid posterior at attempted step 4,018 | Singleton artifact | First domain-1 batch is step 4,001 |
| Seed 9710, fixed-hold R=0 | 1 | Invalid posterior at attempted step 4,011 | Singleton artifact | First domain-1 batch is step 4,001 |

These artifacts therefore document one shared seed-9707 pre-shift failure path and four distinct post-switch seed/stream paths. The post-switch failures occur within 9–17 completed batches after the first abrupt domain-1 batch, but the saved logs lack per-update `g`, `h`, and posterior tensors for those steps. They establish a temporal association, not the causal update. The seed-9709 pre-switch checkpoint is finite and its NLL rises sharply after step 2,001; the exact failing optimizer update is still unresolved.

The pinned upstream source and `OriginalBGDAdapter` implement the same summed-gradient BGD mean and posterior-scale equations. The stable `exp(-asinh(z))` adapter expression is algebraically equivalent to the pinned fixed-point scale update; it avoids positive-z cancellation but does not bound expansion when the gradient-times-perturbation term is negative. The nonlinearity makes large posterior scales amplify both the next mean update and scale update. This is a mathematically valid runaway mechanism and is directly observed on seed 9707; it remains an unverified mechanism for the later post-switch seed groups. Preserve these numerical outcomes and do not silently clip, change eta, alter the sampler, or replay identical trajectories as independent evidence.

A seed-9709 exact CUDA checkpoint replay is prepared but not launched. It must preserve the source fingerprint, CUDA RNG state, dataset bytes, config digest and trace prefix; run from an isolated clone so the original failures remain immutable; and reproduce rows 1–2,009 byte-for-byte before any step-level attribution is accepted. Defer it until it can use a GPU slot without displacing the frozen 360-attempt Track A roster.


## Diagnostic telemetry coverage audit (2026-11-27)

A schema inspection on Mtech compared a completed original-BGD Track A run and a v5 VG-BGD primary trace/summary. The prequential traces contain prediction metrics, surprise, posterior KL, gradient-conflict scalars, volatility/rate proxies, alarm state, applied volatility, cap fraction, and mean added variance. The v5 summary additionally contains final posterior-standard-deviation quantiles, final layer standard deviations, cumulative diffusion summaries, final per-domain retention, and aggregate gradient/update fields. The completed Track A run summary contains analogous evaluation and retention aggregates.

This supports reconstructing scalar per-step Q-mean proxies and cumulative mean-Q, aligned with environment truth, plus NLL/accuracy and recorded detector diagnostics. It does not provide per-step posterior-variance quantiles, per-layer Q, parameterwise cumulative Q, full per-step gradient/update norms, or the time trajectory of gate saturation. The historical v5 primary checkpoints are absent, so those traces cannot be recovered by replaying the final state. The corresponding requested figures cannot be honestly claimed complete from current artifacts. If those views remain necessary after the frozen Track A roster, add explicitly versioned telemetry and run a small, preregistered, instrumented diagnostic under the frozen scientific protocol; keep it distinct from the existing results. Do not reconstruct missing per-parameter histories from final summaries.

This observability gap does not explain the observed retention loss and is not evidence for any causal hypothesis. The existing evidence remains descriptive, with causal hypotheses unresolved.



### Track A post-authentication audit and second failure preservation (2026-11-27 06:08 Asia/Kolkata)

After Tailscale access returned, the live audit at 06:08:09 IST confirmed the v2 supervisor/wrapper PIDs 29220/29218 and fresh-path retry watcher PID 5096 are still alive. The frozen task-plan SHA-256 remains fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. Queue state: 163/270 successful, 31 active, 76 waiting/retry-queued. Including 90 terminal roster attempts before resume, 253/360 roster outputs have terminal outcomes and 107 remain active or awaiting work. The V100 reports 31,880 MiB used, 621 MiB free, and 96% utilization; the 31-worker set remains full and no further worker passes the 1,500-MiB admission threshold.

Twenty-two additional failed attempt-1 outputs appeared since the earlier preservation snapshot. I verified they were not in the live-worker set, then copied them before their frozen-queue retries. The new append-only archive is results/research_recovery/track_a_attempt1_late_preserved_20261127/ with manifest results/research_recovery/track_a_attempt1_late_preserved_20261127_manifest.json. It contains 111 byte-length/SHA-256-verified files from tasks 168-176, 216-227, and 231, including the saved checkpoint for task 231. The earlier 27-output archive is unchanged.

Failure reconciliation: 21 new seed-9707 outputs (tasks 168-176 and 216-227) fail at attempted step 17 after exactly 16 saved prequential rows with FloatingPointError: Non-finite predictive surprise. The canonical SHA-256 of the first 16 tuples (step, prequential_nll, prequential_accuracy, prequential_brier), serialized as sorted compact JSON followed by newline, is d72d39d265f126b15a216e5364cfa62151e5f74e6208fb452ea133e6a5994151 for all 21, and it also matches the earlier 20 seed-9707 outputs already reconciled in this ledger. This makes 41 condition-labeled outputs sharing the same pre-drift failure trajectory, not 41 independent seed failures.

Task 231 is seed 9708, switch-frequency K4-R0. It fails at attempted step 4018 with an invalid BGD posterior after 4,017 saved prequential rows. Its complete prequential.jsonl SHA-256 exactly matches results/original_bgd_balanced_reference/studies/fixed_hold/H4000-R0/none/seed_9708/prequential.jsonl (4,017 rows); the environment-truth files differ in metadata/length. This is a duplicate learner trajectory and failure, not an independent replication. The existing scheduler remains the only owner of its queued retry; no frozen plan, training source, or running job was changed during preservation or diagnosis.

## New Track A seed-9709 baseline failures (provisional, 2026-11-27)

Tasks 240 and 243 in the frozen 270-task continuation failed on seed 9709 under the original BGD/no-Q treatment, with rapid switches (K2/R0 and K4/R0), strong severity, batch 128. Both traceback into BGDOptimizer.assert_finite() and report an invalid posterior for layer1.0.weight; Q and detector volatility were zero/identity in the saved prequential records. The failure artifacts report 6,679 and 4,012 completed steps, versus 6,678 and 4,011 saved prequential rows. Mean NLL was low over full 1,000-row windows (about 0.03-0.06), then averaged 0.22 over the final 678 rows for K2 and 13.79 over the final 11 rows for K4; the last individual saved NLL values were 21.15 and 23.60. This supports a late numerical runaway associated with these trajectories but does not identify its first causal update or establish a general failure probability.

Before the supervisor's frozen retry, both inactive attempt-1 output directories were copied and per-file hashes/lengths verified in results/research_recovery/track_a_attempt1_late_preserved_20261127_v2/; the manifest is track_a_attempt1_late_preserved_20261127_v2_manifest.json (SHA-256 8463771b2b0c46dbe8f10c8b07f6104b89763eec6cc4fd9316a6119f330ca473). The archived training checkpoints are at cursors 6,000 (K2) and 4,000 (K4), and both have finite posterior standard deviations, so they precede the observed final instability and cannot alone explain the failing updates. These runs are on the frozen retry queue. Do not change source-original BGD semantics or alter the plan to turn these numerical failures into apparent successes; inspect retries and preserve their outcomes.

Follow-up trace detail from the preserved attempt-1 artifacts (2026-11-27): task 243 has a truth-rate proxy of 1.0 at step 4,001; prequential NLL rises from 0.056 at step 4,000 to 2.91, 5.66, 11.27, and 16.42 over steps 4,001-4,004, then reaches 25.26 by step 4,010 before posterior validation fails at the following update. Task 240 has truth-rate proxy 1.0 at step 6,667; NLL rises to 3.39 at that step, 7.86 at 6,668, and 11.92 at 6,669, with later values 20.09 and 21.15 at steps 6,677-6,678 before failure at the next update. The latest checkpoints precede these events (stream cursors 4,000 and 6,000); both have finite posterior tensors, maximum absolute mean 3.583, maximum std about 0.311, and Q=0. No gradient or posterior tensors were saved at the failing updates. The timing is consistent with abrupt-shift prequential degradation preceding numerical invalidity, but the exact optimizer-state/gradient transition that creates the invalid posterior remains unknown.

## Track A task 246 seed-9709 failure (provisional, 2026-11-27)

Frozen queue task 246 is switch-frequency K8-R0, seed 9709, strong severity, batch 128, original BGD with Q=0 and detector identity. Attempt 1 raised `FloatingPointError: Non-finite predictive surprise` after 2,236 completed steps and 2,235 saved prequential rows. Its last saved NLLs were 25.04 and 23.37. The checkpoint at stream cursor 2,000 has finite posterior values (maximum absolute mean 3.58, maximum posterior standard deviation about 0.311, Q=0); later trace values indicate the instability occurred after that checkpoint. The failure artifacts were copied before retry to `results/research_recovery/track_a_attempt1_late_preserved_20261127_v3/task_0246_attempt_01/`, with per-file hashes and lengths in `track_a_attempt1_late_preserved_20261127_v3_manifest.json` (manifest SHA-256 `3b6a491cdaad99a1d8d7d7062e4a445783bedfc6a338c4ad8292cca62b078ec5`). This is a failure of one attempt; it does not establish a general seed-9709 failure mechanism. No gradient or posterior tensors from the failing update were saved, so the first causal transition is unknown. The frozen supervisor owns any retry; preserve and inspect that outcome without altering the scientific configuration.

## Cross-checked isolated posterior-runaway forensics (2026-11-27)

The frozen Track A queue ended with 215/270 continuation successes and 55 failures (42 checkpointless interruption failures and 13 numerical failures); all 360 primary roster slots have terminal outcomes when the 90 pre-continuation outcomes are included, with 305 successes and 55 failures. The 55 failed continuation outputs were preserved before further work in `results/research_recovery/track_a_terminal_failures_preserved_20261127_v1/` (343 files, 251,103,141 bytes; manifest SHA-256 `a9259b18e189d9a2eb8cf5ae1512ed4852bebfa190da9e087cf1e8f6da7a65e0`).

The 42 jobs initially lacking checkpoints were retried into fresh isolated output directories with the original scientific settings. All 42 failed after 16 saved prequential rows and share first-16-row canonical trace hash `5f4fe9e0166237fc22c29effb082fc7a7f391326f96f4ecdab6a5574ccd0fb7e`; they therefore represent one seed-9707 trajectory repeated across condition labels, not 42 independent evidence units. They were not silently accepted as successes.

Three isolated per-update traces were recorded from copied/preserved run state. For seed 9707 the maximum posterior standard deviation increases from approximately `1.97e5` to `3.09e20` by update 16, with maximum posterior mean `3.19e21`; the next prediction produces non-finite logits/probabilities. For seed 9709 task 243, the cursor-4,000 checkpoint replay fails after 12 updates as maximum standard deviation increases from `5.61e14` to `2.5e33` and maximum mean to `2.56e34`. For seed 9709 task 45, the cursor-10,000 replay fails after six updates as maximum standard deviation increases from `1.74e7` to `8.45e23` and maximum mean to `5.23e25`. These exact diagnostic artifact paths and per-update records are under `results/research_recovery/track_a_debug_seed9707_step17_v5/`, `results/research_recovery/track_a_debug_task243_resume_v1/`, and `results/research_recovery/track_a_debug_task0045_resume_v1/` respectively.

Across these traces, many sampled curvature estimates are negative while the source-faithful scale update `std *= exp(-asinh(std*h/2))` yields large positive log-scale gains. This supports posterior-scale runaway as the mechanism in these inspected trajectories. It is not evidence that every roster failure has the same cause or a population-level failure probability; the seed/condition duplicates are not independent. The mathematical update is source-faithful, so the evidence supports an algorithmic numerical-instability limitation rather than an established implementation defect. No clipping, eta changes, sampler changes, or source-semantic repair was made.

## Track A original-BGD baseline characterization and evidence limits

The provenance-aware characterization analysis is preserved in results/research_recovery/track_a_analysis_20261127_v2/. The first analysis output is retained at _v1; row-level reconciliation showed its classification function had allowed scheduler execution_failure labels to override explicit numerical FloatingPointError artifacts. The classifier now prioritizes numerical failure evidence and then resource evidence, with scheduler classifications retained as separate provenance. Focused analyzer tests pass 8/8.

Across 360 planned output records, corrected statuses are 249 completed_validated, 86 scientific_failure, and 25 resource_failure. All 67 conditions have at least one validated seed, but every condition is below its five-seed planned coverage. The output selected 249 condition-seed records for descriptive summaries; the analysis computes no confirmatory p-values. The failures include correlated repeats of the same seed/stream path and cannot be treated as independent replicates. The 42 fresh-path checkpointless retries all reproduce one seed-9707 trajectory and fail after 16 saved rows. Of 25 resource-retry records, 14 complete with valid outputs and 11 end in numerical failure (nine early seed-9707 failures and two invalid-posterior failures). This documents retry coverage and failure persistence; it does not demonstrate comparative VG-BGD benefit or a population-level failure probability.

### Gate 4 current judgment

The directly observed posterior-scale runaway on three isolated source-original BGD paths is a supported explanation for those trajectories. The shared seed-9707 trace prefix demonstrates that many condition-labeled failures collapse to one repeated numerical path. Other seed-9709 late failures have per-update evidence from isolated checkpoint diagnostics, while not every failure in the full roster has been forensically replayed. Incomplete five-seed coverage, shared trajectories, and missing historical per-step parameterwise telemetry limit causal and comparative claims. The evidence supports a real numerical-stability limitation in the source-faithful baseline and rejects treating these numerical failures as scheduler-only execution failures. It does not establish a general probability of failure, prove a single cause for all conditions, or pass a proposal-level VG-BGD effectiveness claim. Gate 4 remains partially satisfied for the identified paths and open for broader causal attribution and required figure coverage.

## Required diagnostic figure coverage update (2026-11-27)

The frozen v5 trace set supports additional descriptive plots. The original four trace figures remain in results/research_recovery/v5_trace_figures_20261124_v2/ with their source-input hash manifest. The additional reproducible figures, produced by scripts/research_recovery/plot_v5_diagnostics_additional_20261127.py and verified against 60 input hashes plus seven output-image hashes, are in results/research_recovery/v5_trace_figures_20261127_additional_v3/. The frozen source run IDs are primary_R{0,200,3200}_{none,proposal_constant,proposal_global,proposal_selective}; source revision is 6779b37 with fingerprint 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa.

| Required diagnostic | Status | Reproducible figure |
|---|---|---|
| 1. Prequential NLL versus step | Available | v5_trace_figures_20261124_v2/prequential_nll_accuracy.png |
| 2. Prequential accuracy versus step | Available | v5_trace_figures_20261124_v2/prequential_nll_accuracy.png |
| 3. Per-domain accuracy versus step | Available | v5_trace_figures_20261124_v2/per_domain_accuracy.png |
| 4. Historical retention AUC trajectories | Available, reconstructed from post-acquisition evaluator snapshots and registered reference steps | v5_trace_figures_20261127_additional_v3/retention_auc_trajectories.png |
| 5. Final forgetting decomposition by domain | Available, Eq. 20 saved summary values | v5_trace_figures_20261127_additional_v3/final_forgetting_by_domain.png |
| 6. Surprise versus step | Available | v5_trace_figures_20261127_additional_v3/surprise_trajectories.png |
| 7. Posterior KL versus step | Available, null gaps retained | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 8. Gradient conflict versus step | Available where recorded, null gaps retained | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 9. CUSUM versus step | Available as persistent detector evidence | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 10. Volatility versus step | Available | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 11. Q versus step | Available as per-update mean added variance | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 12. Cumulative Q versus step | Available as cumulative per-update mean added variance | v5_trace_figures_20261124_v2/detector_q_trajectories.png |
| 13. Posterior variance-ratio quantiles | Available at final checkpoint only, not as a time trajectory | v5_trace_figures_20261127_additional_v3/final_posterior_variance_ratio_quantiles.png |
| 14. Gate saturation | Available from saved gate-floor, near-unit, and cap fractions | v5_trace_figures_20261127_additional_v3/gate_saturation_trajectories.png |
| 15. Layer-wise Q | Not available; no per-layer Q was recorded | No figure |
| 16. Parameter-wise cumulative Q | Not available; no parameter-wise Q history was recorded | No figure |
| 17. Gradient/update norms versus step | Not available; only terminal/aggregate gradient fields exist, not the per-step norm trajectories | No figure |
| 18. Detector activation versus true shift windows | Available, aligned with saved true drift-rate proxy; alarm markers shown | v5_trace_figures_20261127_additional_v3/detector_vs_true_drift.png |
| 19. Retention deterioration aligned with Q events | Available as descriptive evaluation accuracy versus cumulative Q; not causal attribution | v5_trace_figures_20261127_additional_v3/retention_vs_cumulative_q.png |
| 20. Adaptation-retention Pareto comparisons | Available for the one-seed v5 comparisons | v5_trace_figures_20261124_v2/adaptation_retention_pareto.png |

This supersedes the earlier telemetry audit only for items 4, 5, 13, 14, 18, and 19: additional figures now exist, and the prequential trace schema includes gate saturation fractions. The three unavailable figures remain unavailable because their required parameterwise/layerwise/time-varying telemetry was not stored. No attempt was made to synthesize those histories from terminal summaries. The current figure set is therefore 17/20, and the three missing views remain an instrumentation gap for future preregistered runs. Every available figure is descriptive, uses one seed per v5 method/rate cell, and belongs to B512 exploratory work; none substitutes for the proposal's blocked B128 controlled design.

## Track A event-level recurrence and transient summaries

The additional reproducible event analysis at results/research_recovery/track_a_event_analysis_20261127_v2/ reads the corrected analysis report and selects one validated record per condition/seed. It contains 75 recurrence-study event rows from 30 validated custom-visit conditions, including 30 returns to previously seen domains. Accuracy from immediately before return to the registered endpoint has a mean increase of 0.0333 and median 0.0185 (range 0.001 to 0.213). These are event-window changes, not a causal estimate of memory benefit; conditions share seeds and the analysis is descriptive.

Among 67 validated transient condition-seed records, maximum transient damage has mean 0.00304 and median 0.002 (range 0 to 0.038); mean time-weighted damage has mean 0.00149 and median 0.0005. All 67 were already at the registered recovery reference before the return interval, so the data do not identify post-return recovery latency. Final accuracy minus the pre-pulse reference has mean 0.00130 and median 0.001 (range -0.002 to 0.006). This supports small measured transient damage for these tested source-original BGD cells, with incomplete five-seed coverage and no inference to other settings.

Adaptation latency remains unavailable because independent adaptation targets were not supplied. Detector-rate correlation is not applicable to these original-BGD runs with detector disabled; null estimates do not constitute detector calibration. The selected-run summary also records NLL, accuracy, Brier, ECE, forgetting, retention AUC, posterior standard deviation/plasticity ratio, wall time, and peak CUDA allocation. All are descriptive over correlated conditions and seeds.

### Event-analysis provenance addendum

The final event-summary bundle is results/research_recovery/track_a_event_analysis_20261127_v3/. Its manifest binds the analysis script, corrected Track A input report, recurrence/transient CSVs, and summary JSON. All five file hash/size records verified. The v3 metrics match the scope-specific v2 results; it supersedes v2 for provenance-complete use while preserving both earlier output directories.

### Superseding classification correction and proposal context (2026-11-27)

The earlier 305-success/55-failure and 249/86/25 status summaries are superseded. Latest-attempt status across 360 planned output records is 249 validated, 42 execution failures, 25 resource failures, and 44 scientific failures. The continuation itself is 215/270 valid; the 90 earlier outputs are 34 valid and 56 failed. The 42 checkpointless retry diagnostics are separate from this roster and reproduce one numerical seed-9707 trajectory after 16 saved rows. Forty-two stale `failure.json` files do not override the final execution-failure status. All 67 conditions remain short of five valid seeds. Corrected analysis v4 and event analysis v5 manifests are in the ledger.

The November 5 proposal is now recovered and all 14 pages read. Its B128 calibration gate remains failed at seed 9707, step 17; no protocol-preserving repair has passed. Track A is original-BGD descriptive characterization and cannot establish VG-BGD benefit. The complete proposal-to-evidence alignment is in `PROPOSAL_READ_AND_ALIGNMENT_20261127.md`.

Final reproducibility pointers: Track A analysis v5 is hashed against immutable input-ledger snapshot `results/research_recovery/track_a_analysis_input_ledger_20261127_v1.json`; event analysis v6 consumes that v5 report. Their manifests are hash-verified, and all corrected status/event counts are recorded in the campaign ledger. Event outcomes are descriptive only and do not test proposal H4 comparison of VG-BGD versus immediate-spike methods.
