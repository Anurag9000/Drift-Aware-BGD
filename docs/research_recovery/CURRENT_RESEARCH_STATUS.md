# Current research status

Snapshot: 2026-11-24 on MtechDEServer1, branch main at 6779b3770b7862b04933f7d94aa6a43e1db014a9. Preserve all prior dirty work and results.

## Completed during this continuation

- Full current test suite passed: 950 passed during source-first verification.
- BGD, FOO-VB, and VBS upstream blob checks passed: 23/23, 5/5, and 17/17.
- Synthetic source-first integration smoke passed 19 cases; FOO-VB CPU smoke passed with exact checkpoint-resume equivalence. These are engineering checks, not research outcomes.
- Source-first pipeline verify receipt was created with passed status.
- B/C v5 12-run primary traces were revalidated independently. Every primary passes all current trace, data, identity, schedule, exposure, Q replay, evaluator, and metric consistency checks except the missing final checkpoint.
- The saved B/C verdict was independently recomputed from those traces; all reported numeric comparisons match exactly.
- An evidence-safe new smoke output namespace was added because legacy smoke summaries have no checkpoint and must remain untouched.

## Active work

The formal source-first calibration attempt terminated at the independent stationary audit for seed 9707 with a reproducible numerical failure at step 17. No calibration pass receipt exists. The initial exact replay, eta-scale checks, and eta-by-initial-std factorial are complete and saved. The five-seed paired σ_init replication (seeds 9708-9712) is complete: all ten runs validated, and σ_init=0.06 had lower NLL than 0.015 in every pair. The crossed global-seed by training-seed diagnostic and full training-seed by transformation-seed 2×2 are complete. At global seed 9706, both train=9707 cells failed at step 14 and both train=9706 cells passed 1,000 steps; traces matched across transformation seeds. A separate instrumented initialization-seed by posterior-MC-RNG 2×2 at training_seed=9706 produced three validated passes and one failure: only init=9707/posterior_rng=9707 failed. This shows an interaction in that matrix, while the stream-order matrix shows an independent association; all are exploratory and the formal calibration remains failed. Results/manifests are in `calibration_stream_factorial_*` and `calibration_rng_component_factorial_*` under `results/research_recovery/`. One initial wrapper attempt failed before training due an undefined variable; it is preserved and separated from the corrected v2 runs. The exploratory queue-order versus within-batch mixing 2x2 is complete: the failure followed queue seed 9707 at both within-batch mix seeds. Root-cause resolution still requires a scientifically valid, protocol-preserving repair and reproduction of the registered audit after that repair. The ten-seed factorial remains exploratory.

## Not yet executed

- The registered B128 proposal calibration is failed/blocked at the seed-9707 independent stationary audit. Diagnostic experiments do not alter that status.
- The B128 pilot and 300-job primary factorial have not run.
- Independent v5 checkpoint replay is impossible with current artifacts.
- New VG-BGD variants and causal root-cause interventions remain incomplete. A focused primary-source prior-art matrix and provisional novelty boundary are recorded, but the full review and direct MESU comparison remain incomplete. Proposal-wide figures and optional H4 follow-ups also remain incomplete.
- No current GitHub Actions result was checked.

The v5 one-seed result lowers NLL but loses retention and fails the stated practical go/no-go at R=0, 200, and 3200. It is descriptive only and establishes no statistical superiority.


## Calibration gate update (2026-11-24)

The first source-first calibration attempt stopped at `proposal_stationary_audit_9707`: source-original BGD (B=128, summed gradients, mean_eta=1) generated exploding posterior displacement and nonfinite prequential surprise at step 17, with process diffusion off and detector disabled. The stage state remains `not_run` because its completion receipt was never published. Pilot and primary jobs were not launched. Details: `results/research_recovery/calibration_failure_20261124.json`.

The isolated exact replay, eta=1/128 run, eta=.1 run, and eta-by-σ_init factorial are complete in fresh research_recovery paths. The seed-9707 factorial shows both tested eta values fail at σ_init=.06 and both complete at .015 for this one stream. They are diagnostic only and cannot authorize the registered pilot or primary stages. Five paired seeds completed at both scales. All five σ_init=0.06 runs validated and had lower NLL than their paired 0.015 runs, so 0.015 is not a general stability fix. The crossed global RNG by stream RNG diagnostic and subsequent instrumented factorials are complete. A 10-stream-seed by 2x2 initialization/posterior-RNG study records 28 validated runs and 12 numerical failures. Global RNG factors were isolated, while queue order and within-batch mixing remain coupled; the official calibration is still failed.


The diagnostic exact replay reproduced the step-17 failure with identical 17-line prequential/environment prefixes. A one-factor eta=1/128 run completed 1,000 steps on seed 9707; this shows update-scale sensitivity for that seed, not a general repair. It is diagnostic only and cannot replace the registered B128 setting. Therefore the official calibration gate remains failed and no pilot/primary jobs may launch. See `results/research_recovery/calibration_diagnostic_comparison_20261124.json`.


## Execution ledger

The required staged experiment sequence and exact completion boundary are recorded in `results/research_recovery/campaign_execution_ledger_20261124.json` and `.csv`. In this source-first B128 program, the 300-job primary factorial was not launched because detector calibration failed. The previous B512 B/C suite and essential 67 suite are separate; neither was rerun as part of this program. The optional 10 H4 jobs were not justified without core results.


A fresh `bc_rerun.py status` call on the server reports all 38 jobs in the new B512 v5 B/C plan complete and confirms plan source/orchestration fingerprints match current code. This status is based on saved artifacts; current run validation still finds missing final training checkpoints, so posterior replay remains unavailable. The source-first B128 failure is a different protocol and is not repaired by those B512 artifacts.


## Primary design resolution

Independent `signflip-resolution` checks confirm that 5 paired seeds across 30 hypotheses have minimum exact two-sided p=.0625; nominal .05 rejection is impossible. Six seeds permit nominal resolution but still cannot pass Holm over 30 hypotheses; eleven make Holm resolution reachable, not power-guaranteed. This does not block descriptive estimation by itself, but the confirmatory inference plan needs resolution before the 300-job results could support a significance claim. No seed count or alpha was changed. Full outputs: `results/research_recovery/statistical_resolution_20261124.json`.

## Literature update (2026-11-24)

A targeted primary-source review added BiMU (ICML 2026), STABLE (NeurIPS 2026), and a 2026 Springer uncertainty-driven drift-detection chapter to the literature matrix. BiMU closes broad novelty claims around uncertainty-guided, task-free Bayesian forgetting; STABLE makes adaptive drift-budgeting a known ingredient in task-aware streams. The narrow detector-calibrated additive-Q coupling remains novelty-unresolved. The full literature review and direct empirical comparisons remain open. Details and links are in `docs/research_recovery/LITERATURE_EVIDENCE_MATRIX.md` and `PRIOR_ART_AND_NOVELTY_BOUNDARY.md`.


## Historical v5 trace figures (2026-11-24)

Four reproducible trace-only figures for the 12 B512 v5 primary cells are saved in `results/research_recovery/v5_trace_figures_20261124_v2/`, with input hashes and source identity in `manifest.json`. They cover prequential performance, per-domain trajectories, available scalar detector/KL/gradient/Q traces, and the adaptation-retention comparison. Missing checkpoints prevent replay and parameterwise diagnostics. These figures do not alter the B512-vs-B128 protocol distinction or the failed B128 calibration gate.

The paired scale-diagnostic NLL plot and its input-hash manifest are saved under `results/research_recovery/calibration_scale_replication_figures_20261124/`.


The completed crossed-seed diagnostic and terminal failure records are documented in `docs/research_recovery/VG_BGD_ROOT_CAUSE_REPORT.md` and `results/research_recovery/calibration_seed_cross_results_20261124_v2.json`. The official B128 calibration remains failed.

The stream-seed 2×2 is complete at fixed global seed 9706. Both training_seed=9706 cells (transformation seeds 109706 and 109707) completed and validated 1,000 steps with identical prequential traces; both training_seed=9707 cells failed after 14 steps with `Invalid BGD posterior for parameter layer1.0.weight`, also with identical traces across transformation seeds. This supports a training-seed-controlled stream-order association in this exact configuration and shows no effect from the tested transformation-seed change. It does not establish a general failure rate or pass calibration. Full results: `results/research_recovery/calibration_stream_factorial_results_20261124.json/.csv`; added cell manifest: `results/research_recovery/calibration_stream_factorial_completion_manifest_20261124.json`.


### Ten-stream seed stability factorial (2026-11-24)

A VRAM-admitted server scheduler ran 36 fresh cells and reused four already-validated/failure cells, forming 10 training-stream seeds × 2 model-initialization seeds × 2 posterior-RNG seeds (40 total). Results: 28 runs completed and validated; 12 stopped on the numerical failure path (9 nonfinite prequential surprises, 3 invalid posterior errors). The scheduler admitted up to its free-VRAM budget; a bounded snapshot showed 25 concurrent GPU processes at about 1,032 MiB each and 6,689 MiB free, and the minimum sampled free VRAM was 4,325 MiB. This is exploratory; it does not change the official calibration gate. See `results/research_recovery/calibration_stability_rng_10seed_results_20261124.json/.csv` and `calibration_stability_rng_10seed_factor_summary_20261124.json`.


### Queue order versus within-batch permutation (2026-11-24)

At the exact registered failing seed/config (global/init/posterior seed 9707), a 2×2 intervention independently varied the TaskFreeStream example-queue seed and within-batch permutation seed. Both queue=9706 cells completed and validated; both queue=9707 cells failed numerically, regardless of mix seed. The queue=9707/mix=9707 prequential, environment-truth, evaluation, and failure artifacts are byte-identical to the formal failed run, confirming exact replay. This identifies the source-example order as the trigger in this specific audit; within-batch order was not causal in these cells. It is a stream-sensitive BGD failure, not evidence of a code defect or a license to change the registered sampler. Full records: `calibration_stream_seed_components_*` under `results/research_recovery/`.


### BGD update forensic capture (2026-11-24)

Instrumented failing and passing queue-order replays are byte-identical to their uninstrumented references. In the failing queue=9707 run, `layer1.0.weight` gradient RMS grows to 2.93e10 at step 16; its posterior std and mean maxima before that update are 8.42e4 and 2.19e5. The finite update takes them to 3.09e20 and 3.19e21, and the next prediction is nonfinite. This confirms an exploding BGD trajectory on this example order; no source-code defect or validated fix is established. See `results/research_recovery/calibration_bgd_step_forensic_results_20261124.json` and per-step CSV.

### Pinned upstream versus stable adapter prefix audit (2026-11-24)

A supplemental audit resolved a comparison-summary ambiguity: complete environment-truth files naturally differ when runs stop at different steps. Through the shorter run, queue=9706 matches 1,000/1,000 truth records and queue=9707 matches 12/12 records. Pinned upstream failed after 12 completed records (step 13); the stable adapter reference failed after 16 (step 17). Numeric traces differ from step 1 at floating-point scale. The result supports identical observed input prefixes and an earlier upstream numerical failure, but does not pass or modify official calibration. See `calibration_upstream_step_prefix_audit_20261124.json/.csv`.

### Follow-up source-BGD stability diagnostics (2026-11-24)

The step-forensics interpretation now records that the original BGD posterior scale expands when the sampled gradient-noise covariance is negative. In the exact failed queue, scale maxima rise sharply before the large mean-gradient explosion; the mean update's `eta*sigma^2` coefficient then supplies a plausible feedback path. A one-stream `mean_eta=1/128` intervention completed while the registered eta=1 stream failed, consistent with mean-feedback contributing but not a protocol repair. Source review confirms the B128 path uses pinned original summed-gradient semantics. The task-free shuffled queue remains distinct from the historical authors' per-minibatch within-source sampler.

A ten-cell paired comparison was launched under tmux session bgd-upstream-paired-rerun1-20261124. It applied the pinned upstream direct BGD step to the same ten training-stream seeds already run with the stable adapter, fixing initialization and posterior RNG at 9707/9707. The VRAM-only scheduler completed all ten cells with zero launcher errors; an independent analyzer verified paired records and observed-truth prefixes. Eight pairs completed and validated in both implementations; two failed numerically in both. This exploratory comparison cannot pass the registered gate. The formal B128 calibration remains failed; pilot, 300-job primary and optional H4 remain unrun.

Scheduler launch correction (2026-11-24): the first tmux attempt exited before any training cell launched because the per-cell log filename contained an unescaped seed expression. Its pane output is preserved at results/research_recovery/calibration_diagnostics/pinned_upstream_rng_scheduler_attempt0_failure_20261124.log; the V100 remained idle and no cell outputs were created. The scheduler expression was fixed and the same ten-cell plan was relaunched in bgd-upstream-paired-rerun1-20261124. It later completed all ten jobs with zero launcher errors; paired outcome and trace analysis are recorded below and in calibration_pinned_upstream_rng_comparison_results_20261124.json.

### Pinned-upstream versus stable-adapter ten-stream comparison (2026-11-24)

The repaired analyzer validated all 10 paired cells, their frozen adapter config hashes and paired environment-truth prefixes. Eight pairs completed and validated on both implementations; two failed numerically on both. For training seed 9706 the pinned upstream path stopped at step 15 while the stable adapter stopped at step 18; for seed 9707 the upstream path stopped at step 13 while the adapter stopped at step 18. The other eight paired streams completed 1,000 steps in both implementations. This descriptive matched-prefix result is consistent with a later failure in the stable arithmetic for these two cells, but one pairing per stream does not establish a general stability advantage. It does not identify a protocol-preserving repair and does not change the registered calibration gate. The analyzer's former requirement for per-cell adapter status JSON was invalid for failed cells; it now checks frozen config hashes and the authoritative result-cell identity/count fields. Artifacts: `calibration_pinned_upstream_rng_comparison_results_20261124.json/.csv`.

Current staged decision remains `FAILED_GATE`: do not launch the proposal pilot or primary factorial; optional H4 remains unrun. No GPU workers remain in the completed ten-cell cohort.

### Focused Stage 8A re-verification (2026-11-24)

On the live Mtech main checkout at HEAD `6779b37`, two focused CPU-only pytest batches passed: 120 tests covering BGD golden equations, multi-step upstream parity, Q/detector causality, schedules, metrics, checkpoint integrity and attestation; and 44 tests covering calibration RNG isolation, scientific seed roles, stream pairing, recurrence and dataset/audit provenance. `.venv/bin/python -m compileall -q src tests scripts` also passed. CUDA was disabled for these tests; the dedicated CUDA checkpoint/resume test was not included. These checks strengthen the implementation evidence but do not pass the failed B128 numerical calibration or authorize the pilot/primary stages.

### Full current-checkout test and compile verification (2026-11-24)

The full repository suite on Mtech main HEAD `6779b37` completed with CUDA hidden: 949 passed and one CUDA checkpoint/resume test skipped in 75.61 seconds. `.venv/bin/python -m compileall -q src tests scripts` passed. This current-checkout result includes all tests, not just the focused Stage 8A subset; it supplies no CUDA checkpoint/resume evidence and does not pass the registered scientific calibration.

### Stationary sampler root-cause diagnostic launched (2026-11-24)

A matched 25-stream intervention is running in tmux `bgd-sampler-rng-20261124`. It compares the existing finite no-replacement TaskFreeStream queue against the original source sampler's fresh per-minibatch source permutation on the same stationary domain-0 task pool, holding B=128, eta=1, sigma_init=.06, MC=10, diffusion off, detector off, model initialization 9707 and posterior RNG 9707. Ten existing queue cells are reused as frozen controls; 15 new queue controls and 25 resampling cells are scheduled (40 fresh jobs total). The persistent scheduler admits by live free VRAM only and refills as workers finish. This is a diagnostic sampler intervention motivated by the exact stream-order sensitivity; it cannot pass or alter formal calibration. Plan: `results/research_recovery/stationary_sampler_comparison_manifest_20261124.json`. Results are pending; passive status polling remains subject to the 600-second interval.

Sampler diagnostic first bounded status snapshot (2026-11-24 14:24:20 Asia/Kolkata): the tmux scheduler session was present. V100 memory used/free was 22,716/9,785 MiB at 23% utilization. Recent finish events reached cell index 35; this snapshot did not capture exact active-worker or queue counts. Scheduler remains active and no terminal manifest has yet been verified.

### FOO-VB primary-source and identity review (2026-11-24)

The full 58-page 2021 FOO-VB paper and authors' pinned README were reviewed from server-side sources. Its diagonal Gaussian mean/scale update is algebraically original BGD at eta=1 under matched summed-loss gradients; the README points to the original BGD repository for diagonal code. This is a theory/code lineage, not a distinct baseline. The matrix-variate posterior is distinct and expensive (paper uses 2,500 MC samples and SVD solves); its task-aware vision experiment is outside the primary task-free one-head contract. The paper's continuous task-free PMNIST protocol is closer: B128, sigma_init=.06, shared head, gradual hidden mixture, and sampling with replacement, but reports roughly 93.4% accuracy after 10 tasks and does not provide an evident independent-seed count in the extracted main text. The sampler comparison now running tests the repo's finite-queue distinction on a stationary stream; it is not a reproduction of the full FOO-VB experiment. Full source review and extraction caveat are recorded in LITERATURE_EVIDENCE_MATRIX.md.

### 2026-11-24 sampler comparison update

The first 25-seed stationary queue-versus-source-resampling comparison completed 40 fresh jobs plus 10 reused queue controls. Both variants completed 15/25 seeds (60%); paired outcomes were 7 queue failures rescued by replacement, 7 queue passes reversed by replacement, 8 both-pass and 3 both-fail. The replacement sampler therefore changed seed-specific trajectories but did not improve aggregate completion for the fixed initialization/posterior RNG pairing. This exploratory result does not pass the registered calibration gate.

A second 25-seed comparison at fixed initialization/posterior RNG seed 9706 was launched at 2026-11-24 14:39:31 Asia/Kolkata in tmux session `bgd-sampler-rng9706-20261124`. The scheduler reads live free VRAM before each launch, reserves 1,500 MiB, estimates 1,250 MiB per worker, and refills completed slots. This is a separate exploratory diagnostic only. The original calibration remains `FAILED_GATE`; no pilot, primary experiment or H4 follow-up is authorized by this diagnostic.

The second 25-seed stationary sampler panel (fixed initialization/posterior RNG 9706) completed all 40 fresh jobs in 1,002.2 seconds with zero launcher errors. Scheduler peak concurrency was 40; minimum sampled V100 free memory was 7,909 MiB and terminal free memory was 32,497 MiB. The frozen independent analyzer verified all 25 pair identities and stationary-domain traces. Queue completed 11/25 and replacement completed 14/25; paired outcomes were 9 queue failures rescued, 6 queue passes reversed, 5 both pass and 5 both fail. Failures were nonfinite surprise or invalid BGD posterior, not worker launch/resource errors. Full output: `calibration_stationary_sampler_comparison_rng9706_results_20261124.json`.

Across both fixed RNG pairings (50 repeated-seed paired cells), queue completed 26 and replacement 29; paired outcomes were 16 queue-fail/replacement-pass, 13 queue-pass/replacement-fail, 13 both pass and 8 both fail. Since the same 25 stream seeds recur across two RNG panels, this is descriptive and not 50 independent stream seeds. The sampler intervention changes numerical trajectories and gives a modest aggregate completion increase in these panels, but instability remains in both variants. Aggregate artifacts and provenance hashes are in `calibration_stationary_sampler_two_rng_panels_20261124.json/.csv`, generated by `scripts/research_recovery/analyze_stationary_sampler_two_rng_panels.py`. These exploratory stationary single-source tests do not reproduce the registered multi-source B128 gradual-drift calibration and do not authorize a pilot, primary factorial or H4 follow-ups. No failed scientific cell was blindly rerun: its failure was numerical divergence rather than a transient launcher or resource error, and repeating the same frozen random streams would not fix the diagnosed condition.


### Track A GPU characterization launched (2026-11-24)

The mandatory Track A baseline work is proceeding independently of the failed Track B calibration gate. Three server-side schedulers use dynamic admission based only on live V100 free memory, with a 1,000 MiB per-job estimate and 1,500 MiB free headroom, and refill completed slots.

- track_a_fixed_hold_original_bgd: 25 source-original BGD jobs; rates 0/50/200/800/3200, five development seeds, strong severity, 4,000 stable minibatches per visit. Total horizon varies with transition duration, so this is a fixed-dwell stratum.
- track_a_balanced_original_bgd: 15 source-original BGD jobs; rates 0/200/3200, five development seeds, strong severity, fixed 20,000 calls and equal per-domain exposure.
- track_a_recurrence_transient_original_bgd: 130 jobs; 40 recurrence and 90 transient-recovery cases across five development seeds.

At the 15:48:24 Asia/Kolkata snapshot, the first two schedulers had launched all 40 jobs and finished 11; the third had launched 15/130. The V100 reported 29,610 MiB used and 2,891 MiB free. These are original-BGD/no-diffusion baseline characterizations, not the gated VG-BGD primary and not confirmatory claims. The frozen plans, data receipts, schedules, manifests and event logs are listed in campaign_execution_ledger_20261124.json.


The remaining balanced rate-by-severity baseline cohort is also queued in tmux bgd-track-a-severity-20261124: 60 jobs covering twelve five-seed cells, with mild/medium at all five rates and strong at R=50/800. Strong R=0/200/3200 cells are supplied by the separate 15-job balanced baseline queue. At 15:58:56 the V100 had 667 MiB free; the 60-job queue had not yet admitted a worker and remains under dynamic VRAM admission.

The original-BGD Track A baseline grid was expanded with two more VRAM-admitted cohorts on 2026-11-24. A balanced rate-by-severity cohort has 60 jobs (mild/medium across rates 0/50/200/800/3200; strong at 50/800, with strong 0/200/3200 supplied by the separate balanced cohort). A further 105-job cohort covers ramp shapes (45 jobs: rates 50/200/800 × linear/cosine/power × five development seeds) and switch frequency (60 jobs: 2/4/8/16 switches × rates 0/50/200 × five seeds). Both use source-original BGD with diffusion and detector disabled. The ramp/switch scheduler launched in tmux `bgd-track-a-ramp-switch-20261124` at 16:08:32 Asia/Kolkata. At 16:10:41 all five Track A scheduler processes were alive; that check intentionally did not sample GPU memory or infer per-job progress. Each scheduler admits and refills from live free VRAM. These are baseline characterizations, not gated VG-BGD comparisons. The exact plan, preflight, data/schedule receipts and manifest are listed in `campaign_execution_ledger_20261124.json`.

Track A VRAM-only admission snapshot (2026-11-24 16:13:08 Asia/Kolkata): the Tesla V100-PCIE-32GB reported 31,882 MiB used, 619 MiB free and 18% utilization. Across the five independent queues (335 planned jobs), 61 had been admitted; 30 subprocesses had exited, 31 were still active, and 274 remained queued. Per cohort: fixed-hold 25 launched / 5 finished / 20 active; balanced 15 / 6 / 9; recurrence/transient 21 / 19 / 2, with 109 queued; severity 0/60 admitted; ramp/switch 0/105 admitted. “Finished” here means scheduler subprocess exit, not scientific validation. The admission threshold is not met at this sample; schedulers remain alive and refill based only on live free VRAM. No CPU admission limit is used. Counts and timestamp are recorded in `campaign_execution_ledger_20261124.json`.

### Track A launch-resource failure and admission correction (2026-11-24)

The 16:24:12 VRAM-only snapshot found 30 exited workers, all with nonzero exits. Log review classified 23 as startup allocation failures (CUDA OOM or CUBLAS allocation/initialization failure) and seven as nonfinite predictive-surprise stops: five fixed-hold seed-9707 cells and two balanced seed-9707 cells. Preserve the seven numerical outcomes as scientific failures; do not blind-retry them. The allocation failures are execution failures and are eligible for exact-configuration retries in fresh output directories. Root cause: independent schedulers admitted against the same free-VRAM reading without a shared reservation, briefly overcommitting the single GPU. Severity and ramp/switch scheduler parents were SIGSTOP-paused before any of their jobs launched; already-running workers were untouched. Recurrence/transient remains the sole pending refill queue, while fixed-hold and balanced have no unlaunched jobs. The original plans and partial outputs remain intact. At that sample 31 workers were active and 274 original jobs queued; V100 VRAM was 31,882 MiB used / 619 MiB free. See the ledger for exact cohort counts and outcomes.

A serialized continuation queue was prepared at 16:36 IST, not yet launched. Its 297 entries comprise 274 still-unlaunched original Track A jobs (109 recurrence/transient, 60 severity, 105 ramp/switch) plus 23 exact-configuration retries for confirmed allocation failures (19 recurrence/transient and four balanced). The 23 retries change only output directory and preserve their seed and scientific configuration. Seven numerical failures are excluded from retries. The plan and manifest are frozen at `track_a_vram_serialized_queue_plan_20261124_v1.jsonl` and `track_a_vram_serialized_queue_manifest_20261124_v1.json`; the new single-admitter scheduler is `scripts/research_recovery/run_track_a_vram_serialized_queue.py`. It waits for free VRAM, admits one worker, waits eight seconds to observe VRAM allocation before the next admission, and halts new admissions on a resource or unknown execution failure. It has not launched because the recurrence/transient scheduler must first be paused and its final started indices reconciled without duplicating work. Existing workers continue unchanged.

At 16:45 IST the single-admitter queue was launched in persistent tmux session `bgd-track-a-vram-serialized-20261124`. It owns the 297-row frozen queue and is currently waiting for the live free-VRAM threshold; it is the only pending-job dispatcher. At launch, the immediately preceding sample showed 619 MiB free versus the 2,500 MiB admission threshold. Existing 31 workers continue; the paused cohort schedulers are preserved. No worker from the serialized queue is claimed as launched until its event log records admission.

### 16:45 IST admission handoff snapshot

V100 memory remained 31,882 MiB used / 619 MiB free, below the 2,500 MiB admission threshold. The original 335-job cohort remained at 61 admitted, 30 scheduler exits, 31 active and 274 unlaunched. Per-cohort counts are frozen in the campaign ledger. Severity and ramp/switch parents are paused; recurrence/transient was also paused for the handoff. The single-admitter tmux session now owns the 297-row continuation/retry queue. It will admit only when live VRAM meets its threshold. This timestamp describes the last measured VRAM before the dispatcher launch; no later GPU sample is claimed here.

### 16:55 IST queue snapshot

The V100 remained at 31,882 MiB used / 619 MiB free. Original jobs: 61 admitted, 30 exited, 31 active, 274 not yet started. Active latest prequential-step ranges were fixed-hold 2,945–3,789 (20 workers), balanced 2,494–3,182 (9), recurrence/transient 2,104–2,568 (2). The serialized queue has 297 entries (274 original jobs plus 23 resource retries), with zero admitted and all waiting below its 2,500 MiB VRAM threshold. Total remaining executions including active workers: 328. The snapshot is saved in the campaign ledger.

A provenance-aware Track A synthesis script is prepared at `scripts/research_recovery/analyze_track_a_characterization.py` and syntax-compiled. It consumes the frozen original plans plus the serialized continuation plan, deduplicates exact output paths, verifies completion summaries and trace hashes, separates incomplete/resource/numerical outcomes, exports run-level and condition-level CSV/JSON, and samples prequential/posterior trajectories. It has not been run because the training queues are still active; no interim aggregate is presented as final.

### 17:05 IST queue snapshot

V100 remained at 31,882 MiB used / 619 MiB free. Of the 335 original jobs, 61 had launched, 31 subprocesses had exited, 30 were active and 274 had not launched. Active traces advanced to: fixed-hold steps 3,273–4,182 (19 workers), balanced 2,776–3,594 (9), recurrence/transient 2,429–3,000 (2). The 297-job serialized queue has launched zero and is waiting on the 2,500 MiB VRAM threshold. One new fixed-hold cell (seed 9708, R=0) stopped at step 4,018 with an invalid BGD posterior; it is a scientific numerical failure, not a resource error. There are now eight preserved numerical failures and 23 confirmed allocation failures awaiting fresh-output retries. Total remaining execution attempts: 327 (30 active + 274 original queued + 23 retries). Full counts are in the ledger.

### 17:15 IST queue snapshot

V100 memory was 30,854 MiB used / 1,647 MiB free. Original cohort counts were unchanged: 61 launched, 31 scheduler exits, 30 active and 274 unlaunched. Active prequential-step ranges advanced to fixed-hold 3,594–4,620 (19), balanced 3,039–3,984 (9), recurrence/transient 2,763–3,416 (2). The serialized queue still has 297 jobs waiting and has admitted none because 1,647 MiB is below its 2,500 MiB threshold. Total outstanding execution attempts remain 327. The free-memory change is recorded without attributing it to a specific process.

### Serialized admission adjustment and v2 launch (2026-11-24 17:18 IST)

The first serialized scheduler was stopped before admitting any worker; its 2,500 MiB threshold was unnecessarily conservative after the 17:15 sample showed 1,647 MiB free with 30 existing workers, compared with a previously observed 31-worker state at 619 MiB free. A v2 single-admitter was launched in tmux `bgd-track-a-vram-serialized-v2-20261124` with a 1,000 MiB per-job estimate, 500 MiB reserve, and a 15-second VRAM observation after each launch. It uses the same frozen 297-row plan; no experiment condition or seed changed. V2 halts new admission on a resource or unknown execution error. Worker admission counts will be reported from its event log at the next scheduled snapshot.

### Delayed CUDA initialization and v3 admission handoff (2026-11-24)

V2’s event log shows why a 15-second delay was inadequate: the first two admission snapshots still showed 1,647 MiB free while their Python workers were preparing; the third snapshot finally showed allocation, and two workers then failed with CUDA OOM. The surviving v2 worker (PID 18208, recurrence path `path0120-H1000-R200`, seed 9708) holds 1,004 MiB and continues. Two v2 OOM cells were added to exact-config retries with fresh output paths. The v2 scheduler parent is SIGSTOP-paused; its worker was not interrupted.

A v3 serialized queue was launched in tmux `bgd-track-a-vram-process-init-v3-20261124`. It contains 271 unlaunched original jobs plus 25 allocation retries. It admits one worker only when total free VRAM is at least 1,500 MiB, then waits until `nvidia-smi` reports at least 700 MiB for that worker PID before admitting another. Existing workers are not affected. V3’s event log will determine actual admissions; no post-launch GPU sample is claimed yet.

### Track A execution snapshot (2026-11-24 18:03:49 Asia/Kolkata)

A bounded server snapshot counted Track A run attempts from the five original cohort event logs, the superseded v2 queue, and the active v3 process-initialization queue. The original 335-run plan has 61 launches, 34 terminal scheduler finishes, 27 still-live worker PIDs, and 274 not yet launched by its cohort schedulers. The stopped v2 dispatcher has three launches: two confirmed pre-training CUDA OOMs and one survivor still active. The v3 dispatcher has four launches with per-process VRAM initialization receipts and 292 entries waiting (267 original jobs and 25 resource retries). The stopped legacy cohort plans and v1/v2 waiting rows are superseded by the v3 queue and are not double-counted.

At this snapshot, **324 execution attempts remain**: 32 active (27 original-cohort workers, the v2 survivor, and four v3 workers) plus 292 in the v3 queue. This is 299 original run executions (32 active plus 267 queued) and 25 queued retries. The 34 original-cohort terminal finishes include eight previously verified scientific numerical failures; three additional finishes since the 17:15 ledger snapshot have not yet had their scientific-versus-resource classifications reconciled. The two v2 OOMs are confirmed resource failures. The V100 reported 31,882 MiB used and 619 MiB free, below the v3 launch threshold, so no further admission was justified at this observation. This snapshot does not establish completion or validate scientific outcomes.

### Track A failure classification reconciliation (2026-11-24)

The three additional terminal failures referenced in the 18:03 snapshot are now classified from per-run `failure.json` files and scheduler logs. All three are numerical BGD failures: fixed-hold seed 9709/R=0 stopped at step 4012, fixed-hold seed 9710/R=0 at step 4011, and balanced seed 9709/R=0 at step 4012, each with an invalid posterior after the evaluator trace records the abrupt R=0 switch from domain 0 to domain 1 at step 4001. This raises confirmed Track A scientific numerical failures from 8 to 11. The 23 initial resource failures remain classified as CUDA allocation/initialization failures; the two later v2 OOMs bring confirmed resource failures to 25 and are queued for retry. Thus the 34 original-cohort finishes reconcile to 11 scientific numerical failures plus 23 resource failures, with no remaining unclassified finishes at the 18:03 snapshot. These outcomes are not interchangeable: only the allocation failures are eligible for same-configuration resource retries; the numerical failures remain scientific outcomes pending a protocol-preserving stability investigation.

#### Transition-timing verification for the three newly reconciled numerical failures

The evaluator-only `environment_truth.jsonl` records source-domain counts changing from domain 0 to domain 1 at step 4001 in all three runs above. Their last truth records are at steps 4010–4011, and their failure records report 4011–4012 completed steps. These are early post-transition numerical failures under an abrupt R=0 switch, not failures before any distribution change. They share the previously observed seed-9708 early post-switch signature, while the five seed-9707 failures still occur at step 17 before the first transition. This distinction is important for interpreting the failure population.

### Live run accounting (2026-11-24 18:17:05 Asia/Kolkata)

The v3 dispatcher PID 20068 is present and its event log has no terminal event. Current process-table and `nvidia-smi` evidence shows 31 active GPU workers: 26 from the original cohort schedulers, one v2 survivor, and four v3 workers. A fifth old recurrence child is a zombie whose run artifacts show `status=completed`, 4,600/4,600 steps, and matching summary-declared SHA-256 hashes for prequential, environment-truth, evaluations, and checkpoint files; its SIGSTOP-paused parent has not reaped it into the scheduler event log. Accounting that verified artifact as a completed attempt gives 37 terminal attempts (one completed run and 36 failed attempts: 11 scientific numerical failures plus 25 resource failures), 31 active, and 292 queued. Total planned attempts are 360 (335 original attempts plus 25 resource retries), so **323 execution attempts remain**. The V100 remains at 31,882 MiB used / 619 MiB free, below the v3 1,500 MiB admission threshold. The completed run has artifact integrity evidence but has not yet received independent scientific analysis.

### Track A analysis integrity preflight (2026-11-24)

The prepared Track A analyzer now requires `training_checkpoint.pt`, verifies its SHA-256 and byte count against `summary.json`, and checks that the summary and manifest agree on the completed-checkpoint record before classifying a run `completed_validated`. The new targeted analyzer test passed (1/1), and the analyzer passed `py_compile`. A broader invocation of `tests/test_final_checkpoint_attestation.py` produced two passes and one CUDA OOM in its existing two-step `train_run` test because the active campaign held 31,882 MiB of the V100; the analyzer-only test passed in isolation. No campaign worker was stopped. The CUDA-dependent test remains to be rerun when VRAM permits or under an explicitly CPU-only test configuration.

### Track A progress snapshot (2026-11-24 18:32:52 Asia/Kolkata)

The v3 dispatcher (PID 20068) and all 31 GPU workers remain live. The V100 reports 31,882 MiB used, 619 MiB free, and 8% instantaneous utilization. No queue admission occurred since the previous snapshot: v3 still has 4 launches, 0 finish events, and 292 entries waiting. The workers are advancing: fixed-hold prequential steps range from 5,542 to 7,724 (17 workers), balanced runs from 4,620 to 7,039 (8 workers), the remaining old recurrence worker is at 5,325/6,000, the v2 survivor at 2,776/4,600, and the four v3 workers at 1,698–2,390 of their respective 3,000–6,400-step horizons. Active-run prequential files had mtimes in the 18:32 minute. This is direct progress evidence, not merely process presence.

Accounting is unchanged from 18:21: 37 terminal attempts (one full-run artifact completion and 36 failures), 31 active, 292 queued, and 323 attempts remaining. The v3 admission rule is VRAM-only; at 619 MiB free the next job does not meet its 1,500 MiB gate. The numerical failures remain recorded outcomes, while the 25 allocation-failure retries remain in the queue.

The checkpoint-integrity analyzer change was committed on `main` as `730e496` (`Verify Track A completed checkpoint artifacts`). The commit contains only `scripts/research_recovery/analyze_track_a_characterization.py` and the focused test addition in `tests/test_final_checkpoint_attestation.py`; the targeted test passed again after the commit preparation, `py_compile` passed, and the staged index is empty. Other pre-existing modified and untracked research files remain untouched in the worktree.

### First completed Track A artifact independently validated (2026-11-24)

The run recovered from the unreaped recurrence worker was checked using the committed Track A analyzer's `trace_audit`: status `completed`, 4,600/4,600 steps, all three trace hashes and lengths matched the summary, the final checkpoint hash and byte count matched, and the summary and manifest checkpoint records agreed. It is now one `completed_validated` Track A run, though its metrics remain excluded from final campaign conclusions until the complete plan is analyzed together.

### Track A progress snapshot (2026-11-24 18:45:33 Asia/Kolkata)

The v3 dispatcher PID 20068 remains live. It launched one additional original job after a previous worker exited, so v3 now has 5 launches, 1 finish, 4 active workers, and 291 waiting entries (266 original jobs plus 25 resource retries). The V100 reported 31,858 MiB used, 643 MiB free, and 39% utilization. Across all queues, 31 GPU workers are active; 38 attempts are terminal (one complete run, 36 previous failed attempts, and one new scientific failure); 322 execution attempts remain (31 active plus 291 queued). The total planned attempts remain 360.

The new v3 finish is index 2, `recurrence_transient_pending_26`, output `studies/recurrence/path010-H2000-R0/none/seed_9709`. It ended at `completed_steps=2010` with `Invalid BGD posterior for parameter layer1.0.weight`. Its evaluator trace shows domain 0 through step 2000 and an abrupt switch to domain 1 at step 2001; the last prequential/environment records end at step 2009. This is an early post-switch numerical BGD outcome, not a resource-admission failure. It is retained as a scientific failure; no same-RNG retry was added because no protocol-preserving repair is established. Aggregate failure counts are now 12 numerical and 25 resource attempts. The numerical result is distinct from the 25 resource retries still queued.

Since 18:32, the fixed-hold active step range advanced to 5,789–8,195, balanced to 4,932–7,542, recurrence to 5,750/6,000, the v2 survivor to 3,273/4,600, and active v3 workers to 65–2,893 steps. The new dispatcher admission was confirmed by a process-VRAM receipt for PID 28548 (858 MiB).

### Checkpoint integrity tests rerun without GPU allocation (2026-11-24)

The earlier full-file checkpoint-attestation test invocation hit CUDA OOM because it auto-selected the saturated V100. Re-running the full file with `CUDA_VISIBLE_DEVICES=""` selected CPU and passed all 3 tests in 18.05 seconds. This verifies both training-checkpoint attestation and the Track A analyzer checkpoint receipt path without taking VRAM from the active campaign. The analyzer-only test also passed directly, and its source compiles.

#### Trace-level diagnosis of v3 recurrence failure (2026-11-24)

The failed run's last finite prequential trace shows domain-0 NLL 0.1085 at step 2000, then domain-1 NLL 2.7615 at step 2001 and 4.2073, 5.4939, 11.2197, 10.4884, 24.3368, 20.0408, 25.2565, and 22.4640 through step 2009. The detector and diffusion are disabled in this baseline: every recorded step has volatility 0 and added variance 0. The optimizer then reports an invalid posterior at completed step 2010. This establishes immediate predictive collapse after the R=0 domain switch before the numerical abort, and rules out injected process variance or detector feedback in this cell. It does not isolate whether posterior-scale expansion, the mean update, or another BGD state transition is the earliest internal cause; per-step optimizer instrumentation is not present in this run.

### Track A progress snapshot (2026-11-24 18:56:29 Asia/Kolkata)

The v3 dispatcher remains live (PID 20068). V3 has launched 7 jobs, recorded 2 finishes (one scientific failure and one success), and has 5 active workers with 289 entries waiting (264 original jobs plus 25 resource retries). The other original recurrence worker has completed its 6,000-step run but remains unreaped by its SIGSTOP-paused parent. The V100 reported 31,810 MiB used, 691 MiB free, and 24% instantaneous utilization. There are 31 active GPU workers, 40 terminal attempts, and 320 attempts remaining (31 active plus 289 queued) out of 360 planned attempts. Of the 40 terminal attempts, 3 have completed full runs and 37 are failed attempts (12 numerical, 25 resource).

Two new full-run artifacts were independently audited after this snapshot: recurrence `path010-H1000-R0/seed_9709` completed 3,000/3,000 steps, and `path010-H2000-R0/seed_9708` completed 6,000/6,000. The analyzer found no trace or checkpoint integrity problems in either; both summary and manifest checkpoint receipts matched. Including the previously verified 4,600-step recurrence run, there are now 3 individually `completed_validated` Track A runs. Their metrics are not yet included in campaign-wide aggregates.

Progress counters at this observation: fixed-hold workers 6,000–8,646 steps (17); balanced workers 5,234–7,958 (8); v2 survivor 3,620/4,600; v3 workers 52–2,633 of their configured horizons (5). The v3 queue admitted a seventh worker and returned a 724 MiB process-VRAM initialization receipt for PID 30912. No new resource failures were recorded in the two v3 finishes; the prior resource retry count remains 25.


### Track A live accounting (2026-11-24 19:29:27 Asia/Kolkata)

A timestamped server snapshot found the v3 dispatcher PID 20068 live, with no terminal event. Its event log has 9 launches and 3 finishes; six v3 training processes are visible, leaving 287 v3 plan entries waiting (296 planned minus 9 launched). The other 25 GPU workers are 17 fixed-hold and 8 balanced jobs, for 31 active GPU workers total. The V100 reports 31,834 MiB used, 667 MiB free, and 14% utilization; each visible worker reports 1,028 MiB, so the VRAM-only 1,500 MiB admission threshold is not met.

Across the 360 planned attempts, current count conservation gives 42 terminal attempts and 318 remaining (31 active plus 287 waiting). The last explicit terminal-outcome breakdown, at 18:56:29, was 3 full-run completions and 37 failures (12 numerical, 25 resource). This snapshot did not separately classify the two additional terminal attempts, so no newer success/failure breakdown is asserted. Six v3 workers are active; the v2 dispatcher parent is stopped and the prior v2 survivor is no longer visible as a training process. Full run artifact status for that survivor is not yet refreshed.

Snapshot evidence is saved in results/research_recovery/track_a_runtime_snapshot_20261124T192927IST.json. The next passive monitoring snapshot must be at or after 19:39:27 IST.


### Track A live accounting and artifact validation (2026-11-24 19:41:10 Asia/Kolkata)

The v3 dispatcher (PID 20068) remains live without a terminal event. It has 9 launches and 3 finishes (two successful runs and one already-recorded scientific numerical failure), with 6 active v3 workers and 287 waiting entries. Across the other queues, 17 fixed-hold and 8 balanced workers are active, for 31 GPU workers total. The V100 reports 31,882 MiB used, 619 MiB free, and 17% utilization; each compute process reports 1,028 MiB, below the 1,500 MiB admission threshold for another launch.

There are 42 terminal attempts out of 360 and 318 remaining (31 active plus 287 waiting). The terminal outcomes are now reconciled: 5 individually completed and integrity-validated runs, plus 37 failed attempts (12 scientific numerical and 25 resource). Since 19:29, the v2 survivor completed its 4,600-step run at recurrence/path0120-H1000-R200/seed_9708, and v3 index 1 completed its 3,400-step run at recurrence/path010-H1000-R200/seed_9709. Both passed trace and checkpoint integrity checks. The 5-run independent metric recomputation reports exact prequential aggregate agreement and at most 1.11e-16 retention-metric difference from summaries.

Snapshot: results/research_recovery/track_a_runtime_snapshot_20261124T194110IST.json. Metric audit: results/research_recovery/track_a_completed_run_metric_recomputation_20261124T1941IST.json and its Markdown companion. The next passive snapshot is due after 19:51:10 IST.


### Checkpoint forensics: seed 9709 abrupt-switch numerical failure (2026-11-24)

A CPU-only inspection of the last periodic checkpoint for recurrence/path010-H2000-R0/seed_9709 found it at step 2,000, immediately before the abrupt R=0 domain switch at step 2,001. All 247,210 posterior standard deviations were finite at this checkpoint. Their mean was 0.05743 from initial std 0.06; maximum std was 0.31096. The variance-to-initial-variance ratio had median 0.9742, 99th percentile 1.3080, and maximum 26.86. The failing layer1.0.weight tensor itself was finite at step 2,000.

The trace shows prequential NLL 0.1085 at step 2,000 followed by severe deterioration after the switch; the run aborts at step 2,010 with an invalid-posterior error. Detector and diffusion are disabled, so this cell's collapse is not caused by detector response or injected Q. The finite checkpoint narrows the interval of failure to the subsequent online updates, but does not isolate which BGD operation first becomes invalid. The checkpoint is periodic and is not attested as a completed-run checkpoint.

Detailed tensors, quantiles, hashes, configuration, and trace summary are saved in results/research_recovery/seed9709_pre_switch_checkpoint_forensics_20261124.json. No code was changed and no retry was launched.


### Track A progress snapshot (2026-11-24 19:51:53 Asia/Kolkata)

The same 31 workers remain active (17 fixed-hold, 8 balanced, 6 v3); no finish or new v3 launch occurred since 19:41. The v3 dispatcher PID 20068 is still live, with 9 launches, 3 finishes, 6 active, 287 waiting, and no terminal event. The V100 reports 31,882 MiB used, 619 MiB free, and 21% utilization; each worker reports 1,028 MiB, still below the 1,500 MiB next-admission threshold.

Progress traces advanced: fixed-hold workers are at steps 7,494–10,853 (17); balanced at 6,971–10,091 (8); v3 at 984–4,750 (6, with configured horizons 3,000–8,600). Terminal accounting is unchanged at 42 done (5 validated full runs and 37 failures: 12 numerical, 25 resource) and 318 remaining (31 active plus 287 waiting). This confirms ongoing training despite no completion in this interval.

Snapshot evidence: results/research_recovery/track_a_runtime_snapshot_20261124T195153IST.json. Next passive check is due after 20:01:53 IST.


### Track A progress and new numerical failure (2026-11-24 20:03:00 Asia/Kolkata)

The v3 dispatcher (PID 20068) remains live without a terminal event. It now has 10 launches and 4 finishes: two successful runs and two scientific numerical failures. V3 has 6 active workers and 286 entries waiting. Across all schedulers, 31 GPU workers remain active (17 fixed-hold, 8 balanced, 6 v3). The V100 reports 31,858 MiB used, 643 MiB free, and 3% instantaneous utilization; each worker reports 1,028 MiB, so the 1,500 MiB admission threshold is not met.

One new finish is v3 index 6, output recurrence/path0120-H2000-R0/seed_9709. It failed at step 2,010 with Invalid BGD posterior for parameter layer1.0.weight. Total accounting is now 43 done (5 validated full runs, 13 scientific numerical failures, 25 resource failures) and 317 remaining (31 active plus 286 waiting). No resource retry is appropriate for this numerical failure.

Workers continue advancing: balanced 7,273–10,542/20,000 (8), fixed-hold 7,880–11,299 across configured horizons 20,000–32,800 (17), and v3 1,364–5,195 across 3,000–8,600-step horizons (6).

Snapshot: results/research_recovery/track_a_runtime_snapshot_20261124T200300IST.json. The next passive check is due after 20:13:00 IST.


### Duplicate seed-9709 abrupt-switch failure trajectory

The v3 failure at recurrence/path0120-H2000-R0/seed_9709 (index 6) is a separate planned attempt but not an independent numerical realization from recurrence/path010-H2000-R0/seed_9709 (index 2). Both use training seed 9709 and transformation seed 109709; their first 2,009 prequential rows and first 2,009 evaluator-truth rows are byte-identical. Their step-2,000 checkpoints have identical model, optimizer, detector, temporal-gate, exposure-counter, stream, and CPU/CUDA/Python/NumPy RNG states. Both fail at step 2,010 with the same invalid-posterior error, before their later stream schedules diverge. Their condition IDs and total horizons differ, so retain both terminal attempts in operational accounting, but count this shared prefix once when assessing independent scientific evidence.

Evidence, hashes, state equality checks, and both configurations: results/research_recovery/seed9709_duplicate_failure_trajectory_comparison_20261124.json.


### Track A progress snapshot (2026-11-24 20:13:56 Asia/Kolkata)

No jobs finished or launched since the prior snapshot. The v3 dispatcher (PID 20068) remains live with 10 launches, 4 finishes, 6 active, 286 waiting, and no terminal event. Across schedulers there are 31 active GPU workers (17 fixed-hold, 8 balanced, 6 v3); 43 attempts are terminal and 317 remain. The 43 terminal outcomes are 5 integrity-validated full runs and 38 failures (13 numerical, 25 resource).

All groups advanced according to their per-run prequential traces: fixed-hold steps 8,234–11,737 (17 workers), balanced 7,503–10,983/20,000 (8), and v3 607–5,633 across 3,000–8,600-step horizons (6). The V100 reports 31,882 MiB used, 619 MiB free, and 23% instantaneous utilization. This is verified training progress despite no completion in the interval; free VRAM remains below the v3 1,500 MiB admission threshold.

Snapshot evidence: results/research_recovery/track_a_runtime_snapshot_20261124T201356IST.json. The next passive check is due after 20:23:56 IST.

## Resumed Track A campaign snapshot (2026-11-26 14:56:34 Asia/Kolkata)

The v1 resume dispatcher is active in tmux session `bgd-track-a-resume-20261126` (dispatcher PID 6123). Its immutable plan contains 270 remaining attempts (31 checkpoint resumes and 239 fresh jobs) from the 360-attempt frozen Track A roster. At this snapshot it had 35 launch events and four finish events, all four classified as success. The direct-child process count and scheduler live-PID list both show 31 active workers; 235 tasks are still waiting. Including the 90 attempts terminal before this resume, 94/360 are terminal and 266 remain. No resumed-queue failures or new finish events were observed.

All 31 active output traces had a readable latest prequential step at this check (minimum 2,403; median 8,169; maximum 27,698), confirming advancement. The V100 reported 31,880 MiB used, 621 MiB free, and 7% utilization; free memory is below the dispatcher's 1,500 MiB admission threshold. The dispatcher will consider the waiting queue as memory is released. A separate host sample at 14:46:05 showed 40 CPUs, load average 328.61, and 227 logged-in users; this indicates a heavily shared host, but does not establish the cause of low GPU utilization.

Resume evidence is retained in `results/research_recovery/track_a_resume_queue_plan_20261126_v1.jsonl`, `track_a_resume_queue_manifest_20261126_v1.json`, `track_a_resume_queue_scheduler_20261126_v1.jsonl`, and `track_a_resume_queue_logs_20261126_v1/`. The manifest binds the 270-row plan and frozen source/ledger hashes. Do not analyze the Track A cohort until the resume roster is terminal and any required resource recovery is resolved. Preserve scientific numerical failures as outcomes; do not replay identical random trajectories as resource retries.

The provenance-aware analyzer, `scripts/research_recovery/analyze_track_a_characterization.py`, was corrected to recognize v3 retry-manifest origins and overlay the resumed scheduler's task-indexed outcomes by output directory. Its AST parse and `git diff --check` passed; no tests or incomplete-cohort analysis were run. The active training code and plans were not changed by this analyzer fix.

The server checkout is `main` at `730e496`; the worktree has 76 status entries, so preserve all unrelated dirty and untracked files. The implementation roadmap currently reports 84 `coded_unverified` and 97 `needs_audit` tasks out of 181. This remains a separate incomplete portion of the master research directive.

### Frozen Track A roster identity audit (2026-11-26)

A read-only deduplication of the seven plan sources referenced by the execution ledger yields exactly 360 unique output directories. Every planned job is batch size 128, source-original BGD, summed-loss gradient reduction, and diffusion mode `none`; this is the Track A baseline characterization, not the separate B512 B/C repair campaign or the old essential_67 suite. Scenario counts are balanced 124, custom_visits 61, fixed_hold 25, pulse 90, and rapid_switch 60. Severity counts are mild 70, medium 25, strong 265. Seeds are 9706:74, 9707:76, 9708:74, 9709:68, and 9710:68. Horizons range from 3,000 to 32,800 scheduled updates, with 279 jobs at 20,000. These are development-seed characterization runs; do not present them as confirmatory 41–45 proposal results.

### Source-first receipt status (2026-11-26 15:04:38 Asia/Kolkata)

Read-only `python -m drift_aware_bgd pipeline-status --root . --device cuda` exited 0 and reported the current `verify` receipt as `invalid` due to a stale or incompatible receipt; `calibrate`, `pilot`, `primary`, `diagnose`, `aggregate`, and `analyze` are `not_run` in that receipt chain. This is consistent with the changed source fingerprint and does not supersede the separate documented registered B128 `FAILED_GATE`. No source-first pipeline stage was launched. Rerun verification only after the resource-heavy Track A campaign completes; do not advance calibration or primary from an invalid receipt.

### Track A progress snapshot (2026-11-26 15:08:04 Asia/Kolkata)

The same v1 resume dispatcher (PID 6123) remains live. Counts are unchanged from 14:56:34: 35 launched in the 270-task resume roster, four finished (all successful), 31 active and 235 waiting; including 90 pre-resume terminal attempts, 94/360 are terminal and 266 remain. The scheduler ledger has no new finish or failure event. All 31 active traces advanced again; latest steps range from 2,763 to 28,000, with median 8,646. The V100 reports 31,880 MiB used, 621 MiB free and 11% utilization, still below the next-admission threshold. No worker restart or campaign-plan change was needed.

The read-only source-first pipeline status remains a separate gate: its current verify receipt is invalid against the changed source/runtime contract, and downstream receipt stages are not run. No verification, calibration, pilot or primary stage was started while the Track A workers are using the host.

### Current pinned-source integrity checks (2026-11-26 15:10:50 Asia/Kolkata)

The server-side integrity scripts exited successfully: original BGD 23/23 files match revision `275cab5dfd653d45863ba86fd547dec8d3e4f272`; FOO-VB 5/5 files match `5aa9aaa4ce10705b0ef40a8e52076486c33df854`; VBS 17/17 files match `e48456d852b51594a053ae5d7ed59684cb0f8eaf`. This verifies pinned source bytes only; it does not establish end-to-end paper reproduction, optimizer parity, full tests, or empirical baseline results.

### Receipt mismatch clarification (2026-11-26 15:14:08 Asia/Kolkata)

A direct comparison of the receipt contract with current runtime/source identities showed that the recorded and current source fingerprints are equal (`6d400e17…`). The runtime contracts differ because the receipt pins Git HEAD `6779b377…`, while the server is now at `730e496b…`. Therefore the verify receipt is stale because its runtime Git revision differs, not because the source fingerprint changed. The earlier 15:04 note's source-fingerprint explanation was incorrect; the observed invalid state and downstream not-run stages remain unchanged.

### Track A progress and analysis-integrity snapshot (2026-11-26 15:19:25 Asia/Kolkata)

The dispatcher remains live with 35 launches, four successful finishes, 31 direct worker children, and 235 waiting tasks in the 270-task resume roster. Including the 90 pre-resume terminal attempts, 94/360 are terminal and 266 remain. There are no new finish or failure events. All 31 active traces advanced (latest steps 3,143–28,389; median 9,117). The V100 reports 31,880 MiB used and 621 MiB free, below the 1,500 MiB admission threshold.

The final Track A analyzer was strengthened to call the repository's full `validate_run` audit for every completed artifact, compare the output manifest digest and plan job ID against the exact frozen config, and include the full validator result in each report row. The previous lightweight trace-only helper was removed. AST parsing and `git diff --check` pass; no tests or incomplete-cohort analysis were run.

### Track A analysis coverage correction (2026-11-26 15:25:52 Asia/Kolkata)

The analyzer now points its resumed-queue overlays at the authoritative `results/research_recovery/` directory; inspection found the previous `BASE` identifier was undefined and would have stopped analysis before processing the roster. Condition aggregates now start from every frozen planned output, so conditions with zero valid runs remain visible. They report planned attempt and seed counts, validated and unvalidated seed coverage, per-attempt status counts, and each seed attempt status alongside metrics computed only from validated runs. The repository virtual environment Python 3.12.15 successfully byte-compiled the analyzer, and `git diff --check` passed. The system Python is 2.7.17 and cannot parse this project code; it was not used for validation. No tests were run and the analyzer was not executed against the incomplete campaign.

### Analysis and scheduler control review (2026-11-26 15:28:07 Asia/Kolkata)

The analyzer report now also lists the number of planned conditions, conditions with zero validated seeds, and conditions with incomplete seed coverage. Its CLI summary surfaces planned condition count and zero-valid condition count. The repository Python 3.12 virtual environment byte-compiles the file and `git diff --check` passes; no test suite or incomplete-cohort analysis was run.

Read-only inspection of the active resume scheduler confirms that it polls worker exits and measured VRAM internally, admits another 1,000 MiB-estimated job when free VRAM is at least 1,500 MiB, and requires each worker to initialize at 700 MiB before further admission. It records success and classified failures in the append-only event log. A resource or other execution failure halts new queue admissions; scientific numerical failures are recorded without automatic retry. Therefore recovery of a failure requires reviewing its trace/log and making a protocol-preserving fix or retry decision; the scheduler does not itself fix or retry failures.

### Track A live progress snapshot (2026-11-26 15:30:02 Asia/Kolkata)

The `bgd-track-a-resume-20261126` tmux session and dispatcher PID 6123 are live. The append-only scheduler ledger now shows 35 launches, four successful finishes, 31 active workers, 235 waiting tasks, and no failure finish events in this resumed queue. All 31 active output traces have readable and advancing prequential records (latest steps 3,481–28,774; median 9,555). Including the 90 attempts already terminal before this resume, 94/360 attempts are terminal and 266 remain. The Tesla V100 reports 31,880 MiB used, 621 MiB free, and 3% utilization. The next job requires 1,500 MiB free under the frozen scheduler admission policy, so none currently fits; its internal loop continues checking for released VRAM. No worker restart was needed.

### Resumed-attempt failure provenance in analysis (2026-11-26 15:32:25 Asia/Kolkata)

Static source review showed that training writes `failure.json` on exceptions and the resume path can continue from a checkpoint without clearing the prior failure artifact. The analyzer now gives a live scheduler `in_progress` event precedence over an existing failure file and marks that file as historical in the run row. This prevents an active resumed attempt from being counted as a current failure while preserving the old failure evidence. Repository Python 3.12 byte-compilation and `git diff --check` pass. No test suite or campaign analysis was run.

### Original proposal search refresh (2026-11-26)

A filename-targeted search through the accessible Mtech user home (up to depth six, excluding virtual environments and Git metadata) found no copy named for Drift Dynamics, Volatility-Gated adaptation, Bayesian Gradient Descent, or a BGD proposal. `PROPOSAL_TRACEABILITY.md` remains provisional and grounded in the supplied directive/repository protocol documents; the November 5 proposal itself is still not directly verified. Continue with the specifications available and do not claim proposal-level completeness for unavailable material.

### Roadmap status refresh (2026-11-26)

The read-only `scripts/roadmap_status.py --json` confirms 181 numbered tasks and no task marked verified: 84 are `coded_unverified` and 97 are `needs_audit`. Counts by phase (coded_unverified / needs_audit) are P1 0/6, P2 7/2, P3 4/5, P4 11/7, P5 9/4, P6 11/5, P7 9/7, P8 1/11, P9 3/13, P10 5/10, P11 12/4, P12 8/4, P13 1/10, P14 0/5, and P15 3/4. No roadmap status was promoted based on file presence or prior runs.

### Track A live progress snapshot (2026-11-26 15:40:34 Asia/Kolkata)

The tmux session and dispatcher PID 6123 remain live. The scheduler status endpoint and append-only event log agree: 35 launches, four successful finishes, 31 live worker PIDs, and 235 waiting tasks; no failure finish events have been recorded. Every active worker has a readable trace and advanced since the prior snapshot (latest step 3,828–29,208; median 9,919). The 90 attempts terminal before resumption plus four resumed successes make 94/360 terminal, leaving 266 attempts. V100 memory remains 31,880 MiB used / 621 MiB free; the frozen 1,500 MiB admission threshold is not met, so no additional job currently fits. No worker restart or plan change was made.

### Analyzer unit coverage (2026-11-26 15:45:22 Asia/Kolkata)

The analyzer status resolution and condition aggregation were factored into pure functions so the failure-provenance and planned-cohort behavior can be tested without opening or rewriting campaign results. Added `tests/test_research_recovery_analyzer.py` with cases for an active resume over a prior failure artifact, scheduler resource-failure precedence, and retaining a zero-valid planned condition with explicit seed/status coverage and null metrics. The focused test command passed: 3 passed in 13.33 seconds. Both files byte-compiled under `.venv` Python 3.12.15 and `git diff --check` passed. The incomplete campaign analyzer was not executed.

### Analyzer worker-exit integrity guard (2026-11-26 15:46:46 Asia/Kolkata)

Added a guard that classifies a scheduler-reported successful process exit without a completed summary as an execution/integrity failure, rather than a validated result. If an older failure artifact remains alongside a partial summary after a successful resumed exit, the partial summary status is retained and the artifact is marked historical. The focused analyzer tests now pass 4/4 (11.63 seconds); byte-compilation and `git diff --check` also pass. No campaign results were read or analyzed for this change.

### Pre-resume terminal artifact reconciliation (2026-11-26 15:49 Asia/Kolkata)

A read-only comparison of the seven plan sources, the frozen 270-output resume roster, output manifests/checkpoints/failure records, scheduler launches/finishes, and launch logs reconciles 360 unique planned output directories as 270 resumed plus 90 excluded from the resume queue. Among those 90, 34 have completed summaries (31 scheduler success records; three have completed manifests/checkpoints but no matching finish event in the inspected older log), 31 have explicit `FloatingPointError` records classified as scientific numerical failures, 5 have `RuntimeError` records whose logs match the scheduler resource-failure patterns, and 20 have initialized partial artifacts whose logs also match resource-failure patterns. The v3 queue manifest contains 25 rows labeled as resource retries. These artifact classes are not a final `validate_run` audit, and the retry-to-original lineage still needs an exact mapping check. Preserve the 31 numerical failures as scientific outcomes; do not replay them blindly. At the next permitted live poll, check whether any of the three older launch records without finish events still correspond to live processes before finalizing their disposition.

### Track A live progress and historical PID reconciliation (2026-11-26 15:53:28 Asia/Kolkata)

The current resume dispatcher is live at PID 6123 in the named tmux session. Scheduler counts remain 35 launched, four successful finishes, 31 active, 235 waiting, and no failure finish events. All 31 active traces advanced (latest step 4,260–29,735; median 10,351). The V100 shows 31,880 MiB used, 621 MiB free, and 36% utilization; no additional job meets the frozen 1,500 MiB admission threshold. No worker restart was needed.

A read-only scan also found seven older scheduler launch records without a finish row whose output directories now contain completed summaries; all seven PIDs recorded in those older launch events were absent from `ps` at this check. This spans historical and potentially resumed output paths, so it is an event-to-artifact reconciliation warning rather than evidence of seven live or failed jobs. Three such records fall in the 90 outputs excluded from the resume roster; their artifacts still require the final full validator and the scheduler-event gap should remain explicit.

### Resource-retry lineage reconciliation (2026-11-26 15:56 Asia/Kolkata)

The provisional retry-lineage caveat from the 15:49 audit is resolved. Each of the 25 v3 manifest rows labeled as a retry has exactly one original planned configuration match after removing only `output_dir`; duplicate plan records were deduplicated by original output path. Every matched original attempt is independently classified as a resource failure from its scheduler finish and launch log. All 25 retry output directories are present in the frozen 270-task resume plan, with none already excluded as terminal. This verifies retry planning and lineage, not retry completion: their scheduler results must be checked as the resumed queue reaches those tasks.

### Retry lineage artifact recorded (2026-11-26 15:57 Asia/Kolkata)

Saved `results/research_recovery/track_a_resource_retry_lineage_audit_20261126.json` as a new, exclusive-create derived artifact. It records the 25 retry-to-parent mappings, frozen config identities, parent resource-failure scheduler/log evidence, relevant hashes, and confirmation that all retry output paths occur in the resume plan. Its SHA-256 is `9ecfe06dfd972b47bf5a4415269d7ee8a05f24154ef66837a59648d4348d6cf2`. The artifact explicitly does not claim retry completion or validate the scientific outputs.

### Numerical-failure signature artifact (2026-11-26 16:00 Asia/Kolkata)

Saved `results/research_recovery/track_a_pre_resume_numerical_failure_signature_20261126.json` with hashes for the plan/ledger inputs and all 31 pre-resume FloatingPointError records. Counts are 25 at completed step 17 (all seed 9707), two at step 2,010, two at step 4,012, one at step 4,011, and one at step 4,018; the later six are seeds 9708, 9709, and 9710. The failures span balanced, fixed-hold, custom-visits, and pulse conditions. The artifact preserves the failure records and summarizes signatures only; it does not establish causality, validate outputs, or authorize changing the frozen protocol. SHA-256: `83db061d5b69fcd004f20e65aeae1587a6371d1f9a8ba7af50b7c1ba31ab1f62`.

A companion `results/research_recovery/track_a_resource_retry_lineage_audit_20261126_v2.json` now binds the lineage receipt to all seven unique source plan files used in the comparison. All seven recorded SHA-256 hashes were recomputed and verified, and the 25-retry count matches the parent receipt. Companion SHA-256: `664b99e64de319e00912abf8e1f63dc8603e69803f97c97953398f09ef44d07a`.

### Track A live progress snapshot (2026-11-26 16:03:54 Asia/Kolkata)

The tmux session and dispatcher PID 6123 remain live. The scheduler ledger is unchanged at 35 launched, four successful finishes, 31 active, 235 waiting; no resource, execution, or scientific failure finish has been recorded. All 31 active traces advanced since the 15:53 check (latest step 4,607–30,168; median 10,789), with no missing active traces. The V100 reports 31,880 MiB used, 621 MiB free, and 9% utilization; the 1,500 MiB admission threshold remains unmet. The 25 resource-retry outputs are all present in the frozen resume plan but none has launched yet. Overall 94/360 attempts remain terminal and 266 remain. No restart was needed.

### Track A live progress snapshot (2026-11-26 16:14–16:16 Asia/Kolkata)

The named tmux session and dispatcher PID 6123 are live. Cross-checking the frozen 270-row resume roster, scheduler event ledger, live worker processes, and `nvidia-smi` gives 35 launched, four successful finishes, 31 active, and 235 waiting. Including the 90 terminal attempts reconciled before resume, 94/360 attempts are terminal and 266 remain. There are no resumed failure finish events. All 31 active worker PIDs appear in the GPU compute-process list and all 31 corresponding `prequential.jsonl` traces have current modification times and advanced steps (4,997–30,670). The V100 reports 31,880 MiB used and 621 MiB free; each worker reserves about 1,028 MiB, while the dispatcher requires 1,500 MiB free before admission. No further worker fits at this snapshot. The dispatcher remains responsible for admitting queued work after completions; no manual restart or plan mutation was warranted. The 25 planned resource retries remain pending until their queue positions are reached. Completed artifacts remain subject to full validation after the roster is terminal.


### Track A live progress snapshot (2026-11-26 16:25 Asia/Kolkata)

The resume dispatcher PID 6123 and named tmux session are live. The 270-row resume roster has 35 launches, four successful finishes, 31 active workers, and 235 waiting; no resource, numerical, or execution failure finish has been recorded. Including 90 pre-resume terminal attempts, 94/360 attempts are terminal and 266 remain. Every one of the 31 active PIDs appears in the GPU compute-process list, and every corresponding trace is present and advanced since the 16:14-16:16 snapshot (steps now 5,299-31,052). The V100 reports 31,880 MiB used, 621 MiB free, and 20% utilization; the 1,500 MiB admission threshold is not met. No additional launch, restart, or failure repair is warranted at this check. The dispatcher remains live and will admit queued work when capacity permits. The 25 planned resource retries remain queued; completed attempts still require full validation after the roster is terminal.


### Track A live progress snapshot (2026-11-26 16:36 Asia/Kolkata)

The same read-only snapshot was retried after the first trace-count command returned incomplete output. The dispatcher PID 6123 and tmux session are live; all 31 active worker PIDs exist, and all 31 traces advanced since 16:25 (latest steps 5,672-31,529; no missing traces). The frozen 270-row resume queue remains 35 launched, four successful finishes, 31 active, and 235 waiting. No failure finish is recorded. Including 90 pre-resume terminal attempts, 94/360 attempts are terminal and 266 remain. The V100 reports 31,880 MiB used, 621 MiB free, and 29% utilization, below the 1,500 MiB admission threshold. The dispatcher is still live; no restart, additional launch, or failure repair is warranted. The 25 planned resource retries remain pending in the queue, and completed outputs still require full validation after the roster terminates.


### Track A live progress snapshot (2026-11-26 16:47 Asia/Kolkata)

The dispatcher PID 6123 and named tmux session remain live. The frozen roster is unchanged at 270 rows: 35 launched, four successful finishes, 31 active, and 235 waiting. All 31 active PIDs are alive and appear in the GPU compute-process list; all 31 corresponding traces exist and have modification times newer than the 16:36 snapshot (steps 6,039-31,970). No resource, numerical, or execution failure finish event has appeared. Including the 90 pre-resume terminal attempts, 94/360 attempts are terminal and 266 remain. The V100 reports 31,880 MiB used, 621 MiB free, and 11% utilization, below the 1,500 MiB admission threshold. No additional worker fits, and no restart or failure repair is warranted. The dispatcher remains live to admit queued attempts when capacity permits; the 25 planned resource retries are still pending. Full output validation remains after the roster reaches terminal state.


### Track A live progress snapshot (2026-11-26 16:57 Asia/Kolkata)

The dispatcher PID 6123 and named tmux session remain live. Counts are unchanged: 35/270 attempts launched, four successful finishes, 31 active, and 235 waiting; no failure finish event is present. All 31 active worker PIDs are alive and in the GPU compute list, and every active trace is present and newer than the 16:47 snapshot (steps 6,377-32,403). The V100 reports 31,880 MiB used, 621 MiB free, and 22% utilization, below the 1,500 MiB admission threshold. Including the 90 pre-resume terminal attempts, 94/360 attempts are terminal and 266 remain. No additional worker fits, no failure requires repair, and no restart is needed. The dispatcher remains live for future admissions. The 25 planned resource retries are not yet launched; full artifact validation is deferred until the entire roster is terminal.

### Track A live status and scheduler-policy check (2026-11-26 17:03 Asia/Kolkata)

A bounded Mtech snapshot confirms tmux session `bgd-track-a-resume-20261126` and dispatcher PID 6123 are alive. The scheduler ledger still shows 35 launches and four successful finishes; process and GPU inventories show 31 active CUDA workers. The V100 reports 31,880 MiB used, 621 MiB free, and 11% utilization. Since the admission condition is 1,000 MiB per job plus a 500 MiB reserve, no further task fits at this snapshot. The prior 16:57 snapshot proved all active traces advanced through steps 6,377–32,403; this 17:03 check did not inspect trace counters, so it confirms liveness and occupancy but does not establish additional forward progress. No failed finish was visible in the inspected scheduler tail.

Static review of the live dispatcher source confirms it continues admitting while measured free VRAM is at least 1,500 MiB. Resource and other execution failures halt further admissions; scientific numerical failures are classified separately and do not themselves set the scheduler halt flag. No failure repair or queue change was made because no new failed finish was observed. The 270-task roster therefore remains at 35 launched, four finished, 31 active, and 235 waiting; with 90 prior terminal attempts this is 94/360 terminal and 266 remaining. The 25 planned resource retries have not yet reached launch. Full result validation remains deferred until all attempts are terminal.

Operational note: this check occurred less than 600 seconds after the 16:57 passive snapshot. The next passive campaign poll is due no earlier than 17:13 Asia/Kolkata; use the interval for non-poll research work and do not infer a stall from absent scheduler events alone.

### Seed-9707 numerical-failure lineage and causal diagnosis (2026-11-26)

A read-only cross-condition comparison of the 25 pre-resume failure rows at seed 9707 found that all 25 have the same SHA-256 for their first 16 `prequential.jsonl` rows (`e15a0f509e87f7bf73837f76b36d7ae5b8b0bd2e9cb8bd171acc8045d7a48903`). Thus these are repeated condition-level manifestations of one shared stochastic prefix, not 25 independent numerical trajectories. All record `Non-finite predictive surprise` at completed step 17. This comparison does not establish independence or final validity for other seeds.

The existing exact-seed BGD step-forensic receipt provides a causal mechanism for that shared failure: with batch size 128, ten Monte Carlo gradients, `mean_eta=1`, `std_init=0.06`, detector disabled, and no diffusion, the queue-order seed 9707 trace is byte-identical to the official failure. Gradient RMS for `layer1.0.weight` grows from 68.45 at step 13 to 393.3 at step 15 and 2.93e10 at step 16. The step-16 posterior remains finite after the update but reaches maximum standard deviation 3.09e20 and maximum absolute mean 3.19e21; the next posterior prediction becomes non-finite and the detector rejects its surprise. With only queue order changed to 9706, the same seed/configuration completes and validates, and the traces match its prior passing control. This supports order-sensitive numerical runaway in the source-original BGD updates for this exact seed. It does not establish an implementation bug, a general failure rate, or a scientific justification for clipping, retuning, or replaying the failure. Preserve it as an algorithmic instability/outcome; investigate through prespecified independent seeds and forensic evidence without altering the frozen campaign.

The read-only integrity checker `scripts/research_recovery/analyze_bgd_step_forensics.py` was rerun on Mtech and passed: forensic sidecar hashes, run states, byte-exact trace replay, and the unchanged formal `FAILED_GATE` all verified. No experiment, configuration, or test was run for this check.

### Track A live snapshot with incomplete scheduler reconciliation (2026-11-26 17:14 Asia/Kolkata)

The Mtech snapshot confirms the named tmux session and dispatcher PID 6123 remain alive. The Tesla V100 reports 31,832 MiB used, 669 MiB free, and 6% utilization; `nvidia-smi` lists 31 compute-process entries. This proves the campaign is not complete. The command intended to reconcile current task indices, finishes, waiting tasks, and trace-step advancement failed with a Python quoting syntax error after collecting the process/GPU snapshot. Therefore the last fully reconciled counts remain those from 17:03 (35 launched, four successful finishes, 31 active, 235 waiting; 266 of 360 attempts remain), and they are not asserted current at 17:14. No worker was restarted or altered. Re-run the bounded queue/process/trace reconciliation no earlier than 17:24 Asia/Kolkata.

### Later seed-9709/9708/9710 numerical failures: shared trajectories and shift timing (2026-11-26)

Read-only artifact comparison confirms the two recurrence failures at seed 9709 have byte-identical first-2,009-row prequential traces (SHA-256 `45356b5bef5c4e94bbd5245edcd28df83b2c39937bd5d02c5e08616552de95fb`), first-2,009-row environment-truth traces (`598344a169b31a9536f94e40a1716d4e35a65d09f8dc05d6f7ad4cee388bd19e`), and complete evaluation files (`d63254f9e08f312000ba008f1b20fcd8309c2b198a4ff782b2fcb75a2601f890`). They are the same observed pre-failure trajectory repeated in two recurrence conditions, not independent numerical events. Their full checkpoint files differ by hash; only the `path010` checkpoint was loaded for a state inspection. It is at cursor 2,000 and has finite posterior tensors (maximum std 0.311 and maximum absolute mean 3.583 across parameters), so this checkpoint alone does not expose the later failing update.

The truth records place an abrupt source change at step 2,001 for both recurrence runs (domain 0 to domain 1, R=0); the optimizer fails during the attempted step 2,010 after the last written prediction at step 2,009. In the fixed-hold R=0 failures, seed 9709 fails during attempted step 4,012, seed 9710 at 4,011, and seed 9708 at 4,018; their preceding truth rows remain in the post-transition domain. These timings associate the later failures with the first batches after an abrupt shift, but the saved checkpoints do not capture the failing updates and this temporal association is not causal proof. The earlier seed-9707 step-forensic mechanism is a separate exact trajectory and must not be generalized to these seeds. No code or protocol change is justified from this evidence alone; a targeted, provenance-bound step replay is the next diagnostic if resource capacity and the frozen campaign permit it.

A second exact-prefix comparison found the two seed-9709 failures at attempted step 4,012 (balanced baseline and fixed-hold R=0) also share byte-identical first-4,011-row prequential traces (SHA-256 `e2a610ba11d83d9df00d60f8fc32f0c1d316eabca5d73119cc9a70053831a27b`) and environment-truth traces (`debb253d715aec3e3e03ad74d0d299f0a96ba8385107ca3c582356588aecd347`). Together with the 25 seed-9707 repeated prefixes and the two step-2,010 recurrence records, the 31 failure rows presently reduce to five distinct seed/stream failure trajectories (the two seed-9708 and seed-9710 cases are singletons). Treating 31 rows as independent failures would overstate evidence. The remaining distinct seeds are still too few to estimate a general instability rate.

The existing `seed9709_duplicate_failure_trajectory_comparison_20261124.json` was also read. It compares every saved checkpoint state field for the two step-2,010 recurrence failures and reports exact equality for model, optimizer, detector, stream, exposure counter, and all recorded RNG states despite different full-file hashes. The companion pre-switch forensic receipt records prequential NLL rising from 0.1085 at step 2,000 to 2.7615, 4.2073, 5.4939, 11.2197, 10.4884, 24.3368, 20.0408, 25.2565, and 22.4640 over steps 2,001–2,009, while diffusion remains zero. This documents a severe prediction collapse after the abrupt domain switch. The receipt explicitly does not isolate which post-switch BGD update first invalidates the posterior; the mechanism for the seed-9709 trajectory remains unresolved pending a source- and checkpoint-bound replay.

### Track A reconciled progress and fresh trace snapshot (2026-11-26 17:24 Asia/Kolkata)

The repaired read-only reconciliation now succeeds. The named tmux session and dispatcher PID 6123 are live. The frozen 270-task roster has 37 launches, six successful finishes, 31 active workers, and 233 waiting tasks; there are no resource, execution, or numerical failure finishes. Including 90 pre-resume terminal attempts, 96/360 attempts are terminal and 264 remain. All 31 active PIDs exist, appear in the GPU compute-process list, and have readable `prequential.jsonl` traces modified after the 17:14 snapshot. Their latest recorded steps range from 672 to 26,931. This verifies forward progress, not just process liveness. The Tesla V100 reports 31,880 MiB used, 621 MiB free, and 25% utilization; the dispatcher needs 1,500 MiB free to admit another job, so no further task fits at this snapshot. Two additional tasks have been launched and two successes recorded since the 17:03 fully reconciled snapshot; no restart or failure repair was necessary. The 25 planned resource retries remain part of the queued roster unless event reconciliation shows otherwise at a later checkpoint. Full artifact validation remains deferred until all 360 attempts are terminal.

### Track A analyzer handling of incomplete and duplicate trajectories (2026-11-26)

Static review of `scripts/research_recovery/analyze_track_a_characterization.py` confirms that per-attempt failure and scheduler classifications remain visible in `runs.csv`/`report.json`; condition metrics use only `completed_validated` runs; duplicate completed rows are deduplicated by `(scientific condition, seed)`; and the report explicitly limits five-seed results to descriptive statistics with no confirmatory p-values. It does not currently coalesce identical failed prefixes across distinct conditions, so the five-trajectory lineage analysis above remains necessary to interpret numerical-failure counts. No analyzer code change is indicated before the queue is terminal and its full current report can be audited.

### Track A reconciled progress and fresh trace snapshot (2026-11-26 17:35 Asia/Kolkata)

The dispatcher PID 6123 and named tmux session remain live. The 270-task queue now has 38 launches, seven successful finishes, 31 active workers, and 232 waiting tasks; no failure finish is recorded. Including the 90 pre-resume terminal attempts, 97/360 attempts are terminal and 263 remain. All 31 active PIDs are alive, present in the GPU compute list, and have output traces modified after the 17:24 snapshot; no active trace is missing. Latest steps range from 182 to 27,117, confirming the resumed and fresh jobs are advancing. The V100 reports 31,856 MiB used, 645 MiB free, and 26% utilization. This remains below the 1,500 MiB dispatcher admission threshold, so no additional job fits now. One additional successful finish and one queued launch occurred since 17:24; the 25 planned resource retries remain part of the pending roster unless later events establish otherwise. Full output validation remains deferred until all 360 attempts are terminal.

### Seed-9709 replay execution constraint (2026-11-26)

The trainer constructs train/predict/evaluation generators on the resolved execution device and checkpoints their states, including `torch_rng_cuda`. Therefore a CPU-only replay from the step-2,000 checkpoint would change the stochastic execution path and cannot identify the exact CUDA failure update. Preserve the frozen campaign workers and their VRAM admissions; perform an isolated, provenance-bound CUDA replay only after the 360-attempt roster is terminal or an independently verified GPU slot is available without displacing a queued roster job. Keep the source run and checkpoint immutable, and bind any replay output to its own explicit artifact identity.

The current server-side `source_fingerprint()` recomputes to `6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa`, matching both seed-9709 failure manifests and the recorded forensic worker source. This confirms the packaged learning sources and pinned upstream snapshots currently match the recorded failure implementation; it does not reconstruct the missing post-switch updates. Preserve this hash as the required source identity for any later CUDA replay.

### Track A reconciled progress and fresh trace snapshot (2026-11-26 17:45 Asia/Kolkata)

The dispatcher PID 6123 and named tmux session remain live. The 270-task queue is unchanged at 38 launches, seven successful finishes, 31 active, and 232 waiting; all seven finishes are successful and no failure event has appeared. Including the 90 pre-resume terminal attempts, 97/360 attempts are terminal and 263 remain. Every active PID remains alive and present in the GPU compute list, all 31 traces exist, and all 31 trace mtimes advanced since 17:35; latest step counts range from 620 to 27,312. This confirms continued training progress. The Tesla V100 reports 31,880 MiB used, 621 MiB free, and 21% utilization, below the 1,500 MiB admission threshold. The frozen dispatcher has no new slot to admit; no restart or failure repair is warranted. Full result validation remains deferred until the full 360-attempt roster is terminal.

### Seed-9709 exact replay design (not yet launched)

Source review establishes a non-destructive exact-replay route for after GPU capacity is available: use an isolated clone root containing byte-identical `src/` and pinned `upstream/` source, point its `data` access at the same dataset bytes, and copy the immutable failed run into the same relative path inside that clone. Keep the original run config unchanged, so its full `config_digest` and saved committed trace prefixes still validate. The source fingerprint already matches the failure receipt; `scientific_condition_id` and `stochastic_run_id` exclude `output_dir`, and `execution_artifact_id` is relocation-stable. Resume the copied run on CUDA only through step 2,010 with an isolated step-instrumentation wrapper. Before interpreting gradients/posterior tensors, require byte-identical replayed prequential and environment-truth rows 1–2,009 against the original. The original results remain untouched. This is a prepared diagnostic design, not an executed replay; do not launch it until a GPU slot is available without displacing the frozen roster.

### Mathematical mechanism permitting BGD posterior-scale runaway (2026-11-26)

The pinned-source adapter computes the original mean update `mu_next = mu - eta * sigma^2 * g` and scale update `sigma_next = sigma * exp(-asinh(sigma*h/2))`, where `g` and `h` are the Monte Carlo summed-gradient and gradient-times-perturbation averages. For large negative `h`, `exp(-asinh(z)) = sqrt(1+z^2)-z` grows approximately as `2*abs(z)`, so `sigma_next` is approximately `sigma^2*abs(h)`. The mean update also grows with `sigma^2`. The finite-positive posterior guard does not impose an upper bound, and therefore does not prevent a very large but finite posterior from becoming non-finite in a later prediction or update. This algebra provides a mechanism by which BGD can run away; it is consistent with the seed-9707 forensic trace but does not prove the same per-update cause for seed 9709, whose post-switch `h` values were not saved. Do not clip or cap the original baseline silently; any stabilization must be a separately specified method with independent evaluation.

### Pinned upstream equation parity for the runaway analysis (2026-11-26)

A direct read of `upstream/bgd_original/optimizers_lib/bgd_optimizer.py` confirms that upstream multiplies PyTorch mean gradients by `batch_size`, averages across MC iterations, applies `mu -= mean_eta * sigma^2 * e_grad`, and applies `sigma = sigma * (sqrt(1 + (sigma*e_grad_eps/2)^2) - sigma*e_grad_eps/2)`. `OriginalBGDAdapter` supplies the same batch scaling and MC averages and replaces only the cancellation-prone scale expression with the algebraically identical `sigma * exp(-asinh(sigma*e_grad_eps/2))`. Thus the runaway equation is present in the pinned source algorithm; the adapter’s stable evaluation does not cap its growth. This parity review does not prove which tensor update caused the seed-9709 failure.

### Track A reconciled progress and fresh trace snapshot (2026-11-26 17:56 Asia/Kolkata)

The dispatcher PID 6123 and named tmux session remain live. The 270-task roster is unchanged at 38 launches, seven successful finishes, 31 active workers, and 232 waiting; all finishes are successful and no failure event is recorded. Including the 90 pre-resume terminal attempts, 97/360 are terminal and 263 remain. All 31 active PIDs are alive and present in the GPU compute list; all 31 traces exist and advanced since the 17:45 snapshot. Latest steps range from 1,065 to 27,503, confirming forward progress. The V100 reports 31,880 MiB used, 621 MiB free, and 19% utilization, below the 1,500 MiB admission threshold. No queued task can be admitted at this capacity; no worker restart or failure repair is indicated. Full result validation remains deferred until all 360 attempts are terminal.

### Track A performance diagnosis and reconciled snapshot (2026-11-26 20:24 Asia/Kolkata)

A bounded read-only Mtech snapshot confirms `bgd-track-a-resume-20261126` and dispatcher PID 6123 are live. The frozen 270-task resume roster has 50 launches, 19 successful finishes, 31 live workers, and 220 waiting tasks; no failed finish is recorded. Including 90 terminal attempts from before this resume dispatcher, 109/360 attempts are terminal and 251 remain. All 31 worker PIDs were present and each had a recent `prequential.jsonl` update (trace ages about 1–23 seconds); the last recorded steps ranged from 698 to 31,893. This establishes active progress, not completion.

The Tesla V100 reported 31,880 MiB used and 621 MiB free, below the dispatcher's 1,500 MiB admission threshold. A point utilization reading was 12%; a six-second `nvidia-smi dmon` sample was 14%, 0%, and 47% SM utilization. Thus VRAM is full enough to block further admissions while this short observation does not show sustained full compute utilization. A `vmstat` sample shortly afterward showed 95% CPU idle, but another immediately preceding load-average read was 323; these resource indicators conflict and are not sufficient to diagnose sustained CPU contention. No worker was restarted or changed.

The fixed-hold R=3200 plan entry for seed 9708 has 32,800 minibatches, batch size 128, ten Monte Carlo gradient samples, ten predictive samples, evaluation every 500 steps, and checkpoints every 1,000. The training loop therefore executes 328,000 training MC samples (each with a forward and backward pass) plus 328,000 predictive MC samples, before evaluation and checkpoint costs. This is a direct, configuration-grounded explanation for high absolute runtime; R=3200 adds transition updates to the 20,000-example-equivalent fixed-hold schedule. Across 31 concurrent processes this creates substantial shared-device scheduling and memory pressure. One example live trace was at step 31,958 of 32,800 when inspected, but it had resumed from a checkpoint; process elapsed time cannot be divided by total trace rows to infer its per-step rate.

A plausible additional throughput cost is the Python-serialized MC loop in `src/drift_aware_bgd/training.py::bgd_train_step`, which performs a CUDA loss-finiteness truth check for every MC sample. Converting a CUDA scalar predicate to Python truth can synchronize the host and device. This mechanism is a profiling hypothesis, not an established causal attribution; no profiler was run. The observed intermittent SM utilization is consistent with launch/synchronization overhead or other underfeeding, but does not identify which factor dominates. Reducing MC counts, changing batch size, or altering the schedule would change the registered scientific computation and was not done. Performance optimization must be separately source-fingerprinted, numerically checked, and evaluated without silently changing the active campaign.


### Track A performance diagnosis and reconciled snapshot (2026-11-26 20:24 Asia/Kolkata)

A bounded read-only Mtech snapshot confirms the named tmux session and dispatcher PID 6123 are live. The frozen 270-task resume roster has 50 launches, 19 successful finishes, 31 live workers, and 220 waiting tasks; no failed finish is recorded. Including 90 terminal attempts before this resume dispatcher, 109/360 attempts are terminal and 251 remain. All 31 worker PIDs were present and every trace had been updated within about 1-23 seconds; last recorded steps ranged from 698 to 31,893. This proves active progress, not completion.

The Tesla V100 reported 31,880 MiB used and 621 MiB free, below the 1,500 MiB admission threshold. Point utilization was 12%; a six-second nvidia-smi dmon sample recorded 14%, 0%, and 47% SM utilization. VRAM therefore blocks further admissions, while this short sample does not show sustained full compute utilization. A vmstat sample shortly afterward showed 95% CPU idle, while an immediately preceding load-average read was 323. These resource indicators conflict and are insufficient to diagnose sustained CPU contention. No worker was restarted or changed.

The fixed-hold R=3200 plan entry for seed 9708 has 32,800 minibatches, batch size 128, ten Monte Carlo gradient samples, ten predictive samples, evaluation every 500 steps, and checkpoints every 1,000. This means 328,000 training MC samples, each with a forward and backward pass, plus 328,000 predictive MC samples, before evaluation and checkpoint costs. This directly explains high absolute runtime; the long transition adds updates beyond the 20,000-step base exposure. Across 31 processes this creates shared device scheduling and memory pressure. One live trace was at step 31,958/32,800; that task had resumed from a checkpoint, so elapsed process time cannot be divided by total trace rows to estimate its per-step rate.

A plausible additional throughput cost is the Python-serialized MC loop in src/drift_aware_bgd/training.py:bgd_train_step, which checks loss finiteness for every MC sample. Converting a CUDA scalar predicate to Python truth can synchronize host and device. This is a profiling hypothesis, not established causal attribution; no profiler was run. Intermittent SM utilization is consistent with launch/synchronization overhead or other underfeeding but does not identify the dominant factor. MC counts, batch size, schedule, and active jobs were left unchanged to preserve the registered computation. Future performance optimization needs a separate source fingerprint, numerical checks, and evaluation.


### Static audit of GPU synchronization in the training hot loop (2026-11-26)

A source-level follow-up narrows the likely GPU underutilization mechanism. For each minibatch, `bgd_train_step` performs ten Monte Carlo iterations and evaluates `if not torch.isfinite(loss)` inside every iteration. On CUDA, using the scalar tensor predicate as a Python boolean requires host-visible completion. `prequential_metrics` separately calls `.item()` three times (NLL, accuracy, Brier) on every minibatch. `OriginalBGDAdapter.step` calls `DiagonalBGD.assert_finite()` every update; that routine loops over each named parameter tensor and evaluates three scalar tensor conditions (finite mean, finite std, positive std). The pinned original MLP instantiated by this campaign has three linear layers, each with weight and bias, so this path includes 18 scalar checks per update. These source paths imply roughly 31 explicit host-visible scalar checks per update for this BGD path, before any diffusion-specific diagnostics. At 32,800 updates, that is about 1.02 million checks for one run. This is an implementation-level explanation consistent with intermittent SM utilization and is a stronger performance hypothesis than the earlier generic launch-overhead note; it remains unprofiled, so its realized wall-time contribution is unknown.

A protocol-preserving optimization candidate is to combine logically independent finite predicates into one device-side scalar before a single host check, and combine the three prequential metric scalars into one transfer. Any such change needs a new source fingerprint, exact-seed numerical/resume comparison, and a throughput measurement on a separate slot or after this frozen roster completes. Do not edit the source used by the active dispatcher: future resumed jobs require the recorded fingerprint and committed checkpoint lineage. No source or active run was changed in this audit.


### Track A interval progress and low-utilization confirmation (2026-11-26 20:35 Asia/Kolkata)

A second bounded snapshot 680 seconds after the 20:24 snapshot confirms the dispatcher and tmux session remain live. The roster still has 50 launches, 19 successful finishes, 31 active workers, 220 waiting, and zero failure finishes; including the prior 90 terminal attempts, 251 of 360 remain. All 31 active traces advanced during the interval. Comparing the same PIDs and output traces, per-worker advances ranged from 354 to 490 minibatches in 680 seconds (about 0.52-0.72 minibatches/second per worker). The V100 remained at 31,880 MiB used and 621 MiB free, and the point utilization reading was 5%. No job could be admitted under the 1,500 MiB free-space policy. This confirms slow but ongoing progress, with low sampled compute utilization; it does not establish completion or a failure.

The source audit now identifies a concrete, high-frequency synchronization hypothesis for this underuse: ten scalar loss checks per update, three `.item()` conversions in prequential metrics, and eighteen Python-visible tensor predicates in the per-step posterior finite check for the six-parameter original MLP. That is approximately 31 host-visible CUDA scalar checks per update, or about 1.02 million across a 32,800-update run. The cause remains unprofiled. Do not edit the live checkout while the dispatcher may launch resumptions that require the current source fingerprint. The scientifically faithful active roster remains unchanged.


### Frozen resume-roster workload accounting (static plan analysis, 2026-11-26)

The immutable 270-row resume plan contains 31 checkpoint-resume jobs and 239 fresh jobs. Resolving each row to its original configuration gives 5,151,200 nominal update steps, 51,512,000 training Monte Carlo samples, and 51,512,000 prediction Monte Carlo samples at ten samples of each type. The total is dominated by 244 standard 20,000-step jobs; four jobs are 32,800 steps, one is 23,200 steps, and the remaining 21 are shorter custom-visit jobs from 3,000 to 8,600 steps. This is the planned workload before subtracting progress already present in the 31 checkpoints, so it is not an estimate of remaining steps or wall time. The queued roster remains scientifically fixed; changing sample counts or shortening schedules to reduce runtime would change the study.


### Snapshot-bounded remaining-work estimate (reference snapshot 2026-11-26 20:35:43 Asia/Kolkata)

Resolving the 31 active task indices from that reconciled snapshot against the frozen plans and subtracting their last trace steps gives 288,095 active-job updates remaining. The 220 waiting task rows are all fresh jobs and contain 4,096,800 nominal updates. Combined estimate: 4,384,895 updates remaining, or 87,697,900 training-plus-prediction MC sample passes at ten of each per update. This excludes evaluation/checkpoint overhead and assumes no new failures or reruns. During the preceding 680-second interval, the same 31 workers advanced a combined 12,841 updates, averaging 18.884 aggregate updates/second (0.609 per worker-second). Dividing the plan-derived remaining updates by that observed aggregate rate gives a rough 64.5-hour forecast from the reference snapshot if throughput and concurrency remain similar. This is not an ETA guarantee: the sample covers one interval, workers may have different per-step costs, and future GPU/host load can change. No campaign state was changed by this calculation.


### Host-resource checks for the Track A throughput diagnosis (2026-11-26, after 20:35 snapshot)

Read-only Mtech resource checks show the repository filesystem has about 1,022 GiB available (91% used), host memory reports about 34 GiB available, and the SSH process is allowed on CPUs 0-39 with no configured CFS CPU quota. Swap usage is about 823 MiB of 2 GiB, but the earlier short vmstat sample showed no sustained swap-in/out after its initial sample. Linux pressure-stall files are unavailable in this environment. These checks make disk exhaustion, a hard per-session CPU quota, and current host-memory exhaustion less plausible as the main cause of the slow steps, but they do not exclude shared host contention or intermittent I/O. The strongest measured bottleneck evidence remains low/intermittent V100 utilization plus the source-level CUDA synchronization points; profiling is still needed to quantify causality. No process, device setting, or run was changed.


### Profiler availability constraint (2026-11-26)

Mtech has NVIDIA Nsight Systems 2020.3.2.6 installed. Its `nsys profile --help` exposes launch-time capture and duration controls but no attach-to-existing-PID option. `py-spy`, `nvprof`, and `perf` were not found in PATH. Therefore the current workers cannot be profiled in place with the installed tooling. A launch-time CUDA profile would require a separately launched training process; the V100 was already at 31,880 MiB used with 621 MiB free and 31 active jobs at the last GPU snapshot, so starting a profiler workload would contend with and risk the frozen roster. Defer profiling until a slot is available without removing queued jobs. No profiler process was launched.


### Track A fresh progress snapshot (2026-11-26 20:46 Asia/Kolkata)

The named tmux session and dispatcher PID 6123 remain live. Reconciliation shows 50 launches, 19 successful finishes, 31 active, 220 waiting, and no failure finishes; 109/360 attempts are terminal when including the prior 90, leaving 251. All 31 active PIDs have fresh traces and advanced since the 20:35:43 snapshot. Across the 31 comparable workers, step advances ranged from 328 to 451, with mean 387.8 steps per worker over 635.7 seconds (0.61 steps/second/worker). No run completed in this interval. The V100 reports 31,880 MiB used, 621 MiB free, and 5% utilization, still below the dispatcher's 1,500 MiB admission threshold. Thus the queue remains unable to admit another run, while the active jobs continue slowly. No retry, restart, or campaign change was made.


### Short CPU/GPU performance sample and worker-thread inventory (2026-11-26, after 20:46 snapshot)

A read-only 10.01-second `/proc/<pid>/stat` sample on the 31 worker PIDs found all 31 still alive and consuming a combined 39.6 CPU cores, or about 1.28 cores per process, on a 40-CPU host. A follow-up `/proc/<pid>/status` inventory found exactly 62 Linux threads in every worker, with all allowed on CPUs 0-39 (about 1,922 worker threads scheduled on 40 CPUs). A five-sample `nvidia-smi dmon` window recorded GPU SM utilization of 12%, 1%, 11%, 39%, and 14%. This is direct evidence of near-saturated CPU consumption alongside low and bursty GPU utilization. It strongly supports CPU-side launch/synchronization and thread-scheduling contention as throughput bottlenecks; it does not identify what portion of each worker's 62 threads is active or which thread-pool library created them, and is not a full profiler trace.

A future performance trial should cap per-process CPU thread pools (for example, through recorded OMP/MKL/OpenBLAS settings or an explicit PyTorch intra-op thread setting), then measure aggregate updates/second and exact-seed resume/output equivalence. Do not apply this by stopping current workers: a controlled dispatcher restart is not currently set up to distinguish an intentional worker restart from an execution failure, and would discard progress since the last checkpoint. No worker, environment, or source was changed.


### Representative worker thread-pool evidence (2026-11-26)

For representative live PID 6563, `/proc/6563/task/*/comm` showed 59 threads named `python`, two `cuda-EvtHandlr` threads, and one `pt_autograd_0` thread. Its memory map contained `libgomp`, `libtorch_cpu.so`, and NumPy's bundled SciPy OpenBLAS library. The safe thread-limit variables `OMP_NUM_THREADS`, `OMP_THREAD_LIMIT`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `TORCH_NUM_THREADS`, and `NUMEXPR_NUM_THREADS` were all unset in that process environment. This corroborates that the 62-thread count is associated with the loaded numerical stack and that no explicit thread cap was configured, but it does not prove which library owns each Python-named thread or how much each pool contributes to CPU time. Future launch-time throughput trials should set and record explicit thread limits and compare aggregate GPU throughput before changing the campaign protocol. Current workers remain untouched.


### Track A reconciled snapshot after CPU profiling (2026-11-26 21:02 Asia/Kolkata)

The live dispatcher PID 6123 and named tmux session remain active. Since the 20:46:18 snapshot, three additional jobs finished successfully and three replacements launched. The roster now records 53 launches, 22 successful finishes, 31 active workers, 217 waiting, and zero failed finishes. Including the prior 90 terminal attempts, 112/360 attempts are terminal and 248 remain. The three just-completed workers exited normally; all 31 current active PIDs have fresh traces, advanced from the prior snapshot, and remain present. For the 28 PIDs active in both snapshots, step advances were 529-688 over 978.6 seconds, averaging 605.6 steps (0.62 steps/second/worker). The V100 reported 31,808 MiB used, 693 MiB free, and 15% utilization; the 1,500 MiB dispatch threshold still prevents another launch.

An isolated CPU-only stream-equivalence check was started to compare 128 real-MNIST batches at default versus one PyTorch intra-op thread. It had produced no result after nearly three minutes under the saturated host. To avoid competing further with the campaign, the diagnostic process was terminated. It created no training result and proves neither equality nor difference between the two thread settings. Do not use it as validation for changing worker environments. The earlier ten-second worker CPU sample and 62-thread inventory remain the available bottleneck evidence; any runtime thread cap still requires a completed equivalence and throughput check before rollout.


### Track A live throughput recheck (2026-11-26 21:17 Asia/Kolkata)

The dispatcher (PID 6123) and its tmux session were still live. Re-reading its append-only scheduler ledger showed 53 launches, 22 successful finishes, 31 active and 217 not yet launched, with no failure finish. The ledger's most recent event was a worker initialization at 20:58:13; the active output traces were still being written at 21:17. V100 memory was 31,880 MiB used and 621 MiB free, below the 1,500 MiB launch reserve.

A fresh 10-second /proc sample across all 31 active worker PIDs measured 39.85 CPU cores combined on the 40-CPU host. All 31 processes had 62 threads, 1,922 total. Host load average was 324.26 at sample start (312 runnable of 2,969 tasks) and 324.45 at the next GPU sample; load includes all host processes, while the 39.85-core worker measurement is specifically this campaign. A five-second nvidia-smi dmon sample showed SM utilization 46%, 17%, 9%, 5%, and 19%. This independently reconfirms CPU saturation and bursty GPU use; it does not by itself prove the speedup from a cap.

Correction to the 21:02 note: a later short check completed for the first ten batches of the real-MNIST five-domain stream. Default intra/inter-op settings and the proposed one-thread settings produced the same stream hash, 28ba46c1aa7afa95f499fce875b6c55ba54c90301944315732ff5610d66073de; dataset split hashes also matched. The earlier 128-step check remained aborted. No CUDA training equivalence or capped-versus-uncapped throughput comparison has been measured. No active worker or dispatcher was changed by this diagnostic.


### Track A dispatcher handoff for capped future launches (2026-11-26 21:29 Asia/Kolkata)

After the independent profile confirmed 39.85 worker CPU cores and 1,922 worker threads, the original dispatcher PID 6123 was SIGSTOPed (not killed); all 31 training PIDs were then reconciled against the frozen roster and exact run-plan commands. The new handoff manager PID 21740 is live in tmux session bgd-track-a-threadcap-handoff-20261126. Its event ledger records 22 prior successful attempts, 31 adopted live workers and 217 waiting rows. It has not launched a duplicate or interrupted an active worker. With 621 MiB free, it correctly waits below the existing 1,500 MiB admission threshold.

The handoff checks the frozen task-plan hash and source/ledger hashes, reconciles PIDs to task indices/output directories, adopts only exact live run-plan commands, preserves existing checkpoints and outputs, and applies a recorded one-thread runtime only to future launches: PyTorch intra-op/inter-op=1 and OMP/MKL/OpenBLAS/NumExpr=1 through a server-side sitecustomize module. The sidecar manager and runtime files are under scripts/research_recovery; training source and frozen plan were not edited. Runtime startup was checked on Mtech: intra-op=1, inter-op=1, one initial OS thread. This is not yet a CUDA training-equivalence or throughput result.

A post-handoff 10-second sample found all 31 adopted PIDs still present, 10 traces advanced by a combined 120 steps (0.387 steps/s per worker averaged over all 31), and the workers consumed 40.04 CPU cores. This noisy short window is consistent with continued CPU saturation; no capped worker has launched yet, so it provides no evidence of a cap speedup. The old dispatcher remains stopped as a rollback handle; do not SIGCONT it while the replacement manager is controlling the roster. Next status-only poll should be no earlier than 21:39 Asia/Kolkata; intervene sooner only for an observed failure or dispatcher/manager issue.


### First thread-capped worker and matched-condition throughput sample (2026-11-26 21:36 Asia/Kolkata)

The handoff manager observed one adopted worker finish successfully, then admitted task 53 (source plan index 79, fresh seed 9709, pulse50-R50-strong) at 21:30:16 with 1,649 MiB free; initialization was confirmed at 848 MiB process VRAM. It is now the first capped worker. Its environment contains the runtime marker and OMP_NUM_THREADS=1; the process had four OS threads at inspection. All earlier workers remained uncapped and were not restarted.

A 30-second live comparison paired this with the still-active uncapped seed-9708 job for the identical pulse50-R50-strong configuration. The frozen plan rows differ only in seed/training_seed/transformation_seed and output directory. The capped worker advanced 191 steps (6.37 steps/s) and consumed 0.21 CPU cores; the uncapped worker advanced 13 steps (0.43 steps/s) and consumed 1.57 CPU cores. During that same window, five-second GPU SM samples were 9%, 39%, 19%, 27%, 36%, and 39%. This is encouraging evidence that the one-thread runtime materially improves this matched condition while reducing its CPU use, but it is a short, single-worker comparison, not a full-run speedup estimate or CUDA equivalence proof. Keep the cap on future launches, preserve the existing active workers, and compare completed-run wall time and scientific output before making broader claims.


### First capped run frozen-plan/provenance check (2026-11-26 21:41 Asia/Kolkata)

For active task 53 / V3 plan index 79, output manifest config exactly equals the frozen plan config (seed 9709, 20,000 steps); task and plan job IDs agree, and the code fingerprint matches the existing Track A source fingerprint 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa. The output has initialized status, prequential and environment traces plus a training checkpoint, and no summary yet. Thus the throughput trial is using the intended frozen scientific condition with the same training source; only the recorded process-thread runtime differs. It remains incomplete, and final checkpoint/summary validation is pending.


### Training-path review for runtime-only thread cap (2026-11-26 21:42 Asia/Kolkata)

Read-only inspection of the server source confirms the model is moved to the requested device, each stream batch is moved to that device before prediction/update, and train/predict/eval RNGs are explicit torch.Generator instances on that same device with seed offsets 11003/22009/33013. Checkpoints save and restore those RNG states plus Python, NumPy, and CPU/CUDA torch RNG state. CPU stream queues also use explicit seeded generators for randperm. The thread-cap sidecar changes CPU thread-pool settings only; it does not alter the frozen config, seeds, training source, device selection, or sampling code. The earlier ten-batch real-MNIST stream and dataset-split checks matched exactly across thread settings.

This code-path review supports treating the cap as a runtime scheduling change, but it is not proof that all 20,000 batches or the full CUDA trajectory are bit-identical. The active capped job's manifest matches its frozen plan and unchanged code fingerprint; retain its complete output for post-run integrity, stream, and scientific-metric validation.


### Handoff-aware Track A analysis preparation (2026-11-26 21:49 Asia/Kolkata)

Updated scripts/research_recovery/analyze_track_a_characterization.py to merge the frozen resume queue ledger with the thread-cap handoff ledger by task index. It verifies each new handoff launch against the task plan's output directory, plan path, and source index; marks adopted workers as legacy runtime; records the capped runtime profile for new launches; and maps handoff success/failure finishes into the analyzer's existing attempt classifications. It still uses the existing full-run validator for completed outputs and was not run over the incomplete cohort.

Added focused coverage to tests/test_research_recovery_analyzer.py. The server-side targeted command, run with CPU thread limits, passed: 6 tests in 9.33 seconds. py_compile and git diff --check also passed. No training source, plan, checkpoint, or trace was changed by this analyzer update.


### Track A handoff status and capped-worker progress recheck (2026-11-26 21:52 Asia/Kolkata)

Correction to the preceding conversational update: the two new handoff finish events were adopted legacy workers (tasks 31 and 34), not capped runs. The recovery roster has 24 successful completions (22 old resume finishes plus two adopted workers finished), 31 live workers, 215 waiting, and no handoff failure. Including 90 earlier terminal attempts, 114/360 are terminal attempts and 246 remain.

Capped tasks 53 and 54 are both live, have four OS threads each, and expose the recorded one-thread runtime marker. Task 53 (seed 9709, pulse50-R50-strong) is at step 8,841/20,000; task 54 (seed 9709, pulse50-R200-mild) is at step 3,529/20,000. Both manifests remain initialized and both have checkpoint/trace output; neither has a summary yet. V100 memory is 31,880 MiB used / 621 MiB free, and the handoff manager PID 21740 is live while the original dispatcher PID 6123 remains stopped. The manager has admitted both capped workers as one slot became available after each adopted worker finished.


### Runtime provenance retained in Track A condition synthesis (2026-11-26 21:54 Asia/Kolkata)

Extended the handoff-aware analyzer so runs.csv and report.json retain execution runtime profiles, and condition-level per-seed status records include scheduler and runtime profile. The report counts observed profiles separately from legacy runs without recorded runtime. This prevents capped and legacy executions from being silently pooled in descriptive aggregates. The focused analyzer module passed again: 6 tests in 7.35 seconds with CPU thread limits; py_compile and git diff --check passed. The analyzer remains unrun on the incomplete campaign.


### PID-reconciled status utility prepared (2026-11-26 21:56 Asia/Kolkata)

Added scripts/research_recovery/status_track_a_threadcap_handoff_20261126_v1.py as a read-only status command. It reconciles both append-only ledgers with /proc command lines, separates successes, live tasks, waiting rows, failures and unresolved PIDs, reports per-worker step/target and thread/runtime profile, and includes dispatcher/manager states and GPU memory. It checks that all 270 frozen task rows remain in the roster. The script was syntax-compiled on Mtech; it has not yet been invoked, preserving the 10-minute campaign polling interval after the 21:52 snapshot. Use it for the next due poll.


### Status utility completion criteria tightened (2026-11-26 21:58 Asia/Kolkata)

Before its first use, tightened the status utility so exit code zero alone is not counted as a successful run. It now requires a completed summary and manifest with the planned step total; otherwise it reports the task under failures/unresolved for investigation. This avoids repeating the mistaken interpretation of scheduler finish events and leaves full trace/checkpoint validation to the research analyzer. The revised status script syntax-compiles and remains uninvoked until the 22:02 poll.


### Track A queue handoff recovery and current throughput (2026-11-26 22:21 Asia/Kolkata)

At the 22:02 status poll, adopted task 39 (source index 65, seed 9708) had stopped at step 9,912 with `FloatingPointError: Non-finite predictive surprise`; its last trace step is 9,911 and its preserved checkpoint is at step 9,000. The v1 handoff manager stopped admitting work on that failure while continuing to monitor the other workers. Task 39 remains unresolved and is queued for a retry after never-attempted frozen tasks; no threshold or experiment configuration was changed.

At the v1-to-v2 supervisor handoff, capped tasks 53 and 54 exited without completed summaries or failure records. Their partial traces and checkpoints remain in their planned output directories (last trace steps 18,659 and 13,620 respectively); these are classified as interrupted/resumable, not as new scientific numerical failures. Their resumptions are queued. The v1 append-only ledger and logs remain preserved. The v1 manager was stopped and a v2 manager started in tmux session `bgd-track-a-threadcap-handoff-v2` (PID 29220 at the latest poll). The v2 supervisor reconciles both handoff ledgers, records retries, and continues admitting jobs after failures instead of leaving available capacity idle.

The v2 audit verifies the unchanged 270-row recovery plan hash and reports 28 successful tasks, 31 live workers, 211 waiting/retry tasks, and three tasks needing retry (39, 53, 54). The 31 workers are 24 legacy workers plus seven newly admitted one-thread workers (source indices 81-87). Between 22:19:40 and 22:21:14, all seven new workers advanced: steps 2,737/3,156; 2,494/2,984; 2,091/2,555; 1,945/2,390; 1,260/1,555; 971/1,221; and 776/1,052. This confirms progress rather than process liveness alone.

Mtech V100 measured 31,880 MiB used / 621 MiB free at 22:19:43 and 31,880 MiB used / 621 MiB free at 22:21:14, with utilization 78% and 92% respectively. The last v2 admission occurred with 1,849 MiB free and initialized at 879 MiB free; the manager is currently below its 1,500 MiB admission threshold and is waiting for workers to release VRAM. Do not lower the reserve based on this snapshot. The v2 roster audit and Python syntax compilation passed. No full-campaign analysis has been run because the cohort is incomplete.

### Track A v2 progress verification (2026-11-26 22:26 Asia/Kolkata)

The v2 roster audit at 22:26 again verified the frozen plan hash and reported 28 successes, 31 active workers, 211 waiting/retry tasks, and retries pending for tasks 39, 53, and 54. A second trace snapshot compared with 22:19:40 confirmed forward movement in all 31 active workers, including each of the seven capped jobs (source indices 81-87). Mtech memory remained 31,880 MiB used / 621 MiB free; GPU utilization was 86%. The v2 supervisor PID 29220 remained live. No worker exited and no new job was admitted because free memory remained below the 1,500 MiB admission threshold. Full-cohort analysis remains deferred.

### Track A worker completion and VRAM slot reuse (2026-11-26 22:32 Asia/Kolkata)

The v2 scheduler recorded adopted task 26 (source index 52, seed 9708) as successful with a completed summary. It immediately admitted task 62 (source index 88, seed 9710) under the one-thread runtime after VRAM became available. The roster audit moved to 29 successes, 31 active workers, and 210 waiting/retry tasks, with the frozen plan hash unchanged. Mtech reported 31,856 MiB used / 645 MiB free at 22:32:01 and 86% GPU utilization. The scheduler remains active; retries for task 39 and interrupted partial tasks 53-54 remain queued.

### Track A slot refill after legacy completions (2026-11-26 22:34 Asia/Kolkata)

After additional adopted workers completed, v2 admitted source indices 88, 89, and 90 as capped runs (tasks 62-64). The latest audit shows 31 successful tasks, 31 active workers, and 208 waiting/retry tasks; retry candidates 39, 53, and 54 remain outstanding. Mtech V100 was at 31,832 MiB used / 669 MiB free and 86% utilization at 22:34:14. Task 64 initialized at 773 MiB free after launch at 1,775 MiB; the manager will wait for the next VRAM release. The frozen 270-task plan hash is unchanged.

### Track A additional completion and slot reuse (2026-11-26 22:35 Asia/Kolkata)

The v2 ledger then recorded task 29 (source index 55) successful with a completed summary and admitted task 65 (source index 91) under the one-thread runtime. The next audit reports 32 successes, 31 active workers, and 207 waiting/retry tasks, with failures/retries unchanged at tasks 39, 53, and 54. Task 65 initialized at 669 MiB free after admission at 1,697 MiB; current free VRAM is again below the 1,500 MiB threshold. The v2 supervisor is live.

### Track A continued completion and admission (2026-11-26 22:39 Asia/Kolkata)

The v2 ledger recorded adopted task 30 (source index 56) successful with a completed summary. It reused the released VRAM slot to launch capped task 66 (source index 92), which initialized at 821 MiB free after admission at 1,649 MiB. The audit now reports 33 successful, 31 active, and 206 waiting/retry tasks; task 39 and resumable tasks 53-54 remain queued. Mtech V100 utilization was 90% with 645 MiB free at 22:39:17. The fixed 270-task plan hash remains unchanged.

### Repeated pulse-condition numerical failure evidence (2026-11-26 22:44 Asia/Kolkata)

A new v2 finish event classified task 57 (source index 83, `pulse200-R0-strong`, seed 9709) as `scientific_numerical_failure`; it failed with `Non-finite predictive surprise` at completed step 9,910. Its last checkpoint is at step 9,000 and its last committed trace row is step 9,909. This is a second seed-level failure in the same condition as task 39 (seed 9708), which failed at completed step 9,912. Both traces are stable and near-perfect through step 9,900, then show a large prequential-loss jump at step 9,901 (NLL 4.229 and 3.820 respectively) before NLL rises into double digits and prediction becomes non-finite. The post-run environment truth records a switch from source domain 0 to source domain 1 at this boundary. The evidence is consistent with a condition-linked instability in the frozen original-BGD trajectory after the abrupt pulse switch; it does not yet identify the exact invalid posterior/logit operation, so this remains a preliminary diagnosis, not a confirmed root cause.

The v2 supervisor queued task 57 for its second attempt and continues the frozen queue. At 22:44, the audit showed 33 successful, 31 active, 206 waiting/retry tasks, and retry candidates 39, 53, 54, and 57. Mtech V100 memory was 31,880 MiB used / 621 MiB free at 22:44:14; 99% utilization. No source, optimizer, detector, plan, or threshold changes were made. Preserve both failed outputs and their checkpoints; do not mask the numerical failure.

### Step-9,000 checkpoint forensic comparison for repeated pulse failures (2026-11-26 22:49 Asia/Kolkata)

Read the preserved checkpoints for tasks 39 (seed 9708) and 57 (seed 9709) on CPU; both are committed at stream cursor 9,000. In each, optimizer mean, std, and last-gradient tensors are finite, with zero non-finite elements; accumulator tensors are zero as expected at a committed step boundary. Mean maximum absolute values are 1.804 and 3.583, and posterior-std maxima are 0.214 and 0.311, respectively. Thus the saved states do not show pre-existing non-finite optimizer state at step 9,000. This narrows the failure window to the subsequent 900-912 updates around the common domain-switch boundary but does not identify the exact first invalid tensor. Both outputs/checkpoints remain preserved and both jobs remain queued for retry. No training source or frozen configuration was changed.

### Track A throughput check under capped and legacy runtimes (2026-11-26 22:53 Asia/Kolkata)

Between 22:51:22 and 22:53:31, active source indices 92 and 93 (capped runtime) each advanced 688 trace steps in 129 seconds (about 5.33 steps/s per worker). The nearest legacy worker, source index 58, advanced from 18,607 to 18,711 in the same observation window (about 0.81 steps/s). These are different conditions and seeds, so the rates are operational observations, not a matched scientific speedup estimate. At 22:53 the audit remained 33 successful, 31 active, 206 waiting/retry; Mtech had 621 MiB free and 99% GPU utilization, with no new VRAM-admitted launch. All existing workers were advancing.

### Track A continued capped-runtime progress (2026-11-26 22:57 Asia/Kolkata)

A fresh 103-second trace comparison found 31 active workers, all advancing. Capped source indices 92 and 93 gained 607 and 523 steps (about 5.9 and 5.1 steps/s); the nearest legacy workers, source indices 58 and 59, gained 78 and 91 steps (about 0.76 and 0.88 steps/s). These remain cross-condition operational rates, not controlled comparisons. The audit is still 33 successful / 31 active / 206 waiting or retry, with tasks 39 and 57 numerically failed and 53-54 interrupted. Mtech V100 was at 31,880 MiB used / 621 MiB free and 99% utilization at 22:57:31, so the v2 supervisor has not admitted another job.


### Track A v2 queue progress and analyzer ledger fix (2026-11-26 23:25 Asia/Kolkata)

The v2 frozen-roster audit at 23:25:01 reports 41 successful tasks, 31 active workers, 198 waiting/retry tasks, and four tasks with recorded failed attempts; the 270-row plan hash remains `fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4`. This is 131 terminal attempts including the 90 attempts already terminal before resumption, with 229 of the frozen 360 still active or awaiting success/retry. V100 memory is 31,880 MiB used / 621 MiB free and utilization was 99% then 94% across the paired snapshots, below the frozen 1,500 MiB admission threshold. All 31 active traces advanced over 21 seconds. Representative legacy workers use 62 OS threads; capped workers use four OS threads. The v2 manager remains responsible for safely admitting replacements when VRAM is released.

A code review found that `analyze_track_a_characterization.py` consumed the original resume and v1 handoff ledgers but omitted the v2 handoff ledger. It also paired a task's most recent launch and finish without respecting retries, which could leave an earlier failure overriding a later live retry. The analyzer now merges v2 events in order, validates each frozen task identity, and treats a later launch as the current attempt until its finish arrives. The focused analyzer suite passes 7/7 and the updated analyzer byte-compiles. This is an analysis-only change; no frozen plan, training code, active process, or result output was changed. The full characterization analysis is still deferred until the complete frozen cohort is terminal and validated.

Existing numerical-failure evidence for tasks 39 and 57 was refined from their traces: both are original BGD, batch-128, pulse200-R0-strong runs; at step 9901, NLL rose from below 0.02 to 4.229 and 3.820 while accuracy fell from 1.0 to 0.117 and 0.141. Their recorded volatility and added variance are zero, so these failures are not caused by process-Q injection. Both later raised `FloatingPointError: Non-finite predictive surprise`; the finite step-9000 checkpoints do not identify the first invalid model activation or posterior update. Treat this as a repeated condition-linked numerical instability, not a confirmed code root cause. No training method, configuration, threshold, or retry result was altered.


### Additional seed-level evidence for pulse200-R0-strong failures (2026-11-26 23:36 Asia/Kolkata)

The seed-9707 output directory is part of the frozen original-BGD plan: its manifest configuration digest matches the planned row and its code fingerprint matches seeds 9706, 9708, 9709, and 9710. It is not included in the 270-row resume queue. Its preserved failure artifact records `FloatingPointError: Non-finite predictive surprise` on completed step 17, with 16 prequential rows and no checkpoint. The environment trace shows source-domain-0 hold throughout those rows; NLL rises from 3.308 at step 1 to 20.466 at step 13 and 26.336 at step 14, while accuracy remains near chance. Volatility and injected variance are zero. This is distinct from the later seed-9708/9709 failures at the pulse switch near step 9,901. The shared source/config provenance rules out a plan/source mismatch but does not identify the first invalid model activation. Preserve the early failure as a separate numerical-instability pattern; defer any retry until a diagnostic cause and a protocol-preserving repair are established.


### Cross-artifact confirmation of the seed-9707 early BGD runaway (2026-11-26 23:40 Asia/Kolkata)

The Track A seed-9707 run's first 16 rows match exactly, for each step, the prequential NLL, accuracy, and Brier score in both `results/proposal_stationary_audit_9707` and the instrumented `stationary_forensic_queue9707_mix9707_seed9707_20261124` run. All three manifests record the same training code fingerprint. This connects the Track A failure to the previously instrumented seed-9707 trajectory despite differences in scenario length, domain count, detector mode, and output path. That independent per-step forensic record found gradient and posterior-scale runaway, including finite step-16 maxima above 1e20 before the next prediction became nonfinite. The Track A artifact itself has no checkpoint before its step-17 failure, so the parameter values are transferred evidence from an identical observed prediction prefix, not directly measured Track A checkpoint state. The original B=128, sum-gradient, eta=1, std-init=0.06 protocol remains unchanged; no clipping, retuning, or sampler change is justified as a repair to this frozen baseline.


### Track A VRAM slot refill and queue reconciliation (2026-11-26 23:42 Asia/Kolkata)

The v2 manager is live in `bgd-track-a-threadcap-handoff-v2`. Across the 23:40:24–23:40:45 paired audit, successful resumed tasks moved from 45 to 46, active workers from 31 to 30, and the waiting/retry queue from 194 to 193. Thirty of 31 still-active traces advanced; the remaining worker completed successfully. Once free VRAM reached 1,649 MiB, the manager admitted task 80 (a frozen source-plan resource-retry output), which initialized at 758 MiB process VRAM with 887 MiB host-free. The next roster audit reconciled to 46 successes, 31 unique active task PIDs, and 193 waiting/retry tasks (270 total); the V100 then reported 645 MiB free. No admission threshold or plan was changed. The latest active set includes the capped task-80 worker; resource and scientific failures remain recorded for the manager's queued retry policy.

The Track A seed-9707 failure is now reconciled against the existing per-update forensic run: all 16 prequential NLL, accuracy, and Brier values match exactly across the Track A output, registered stationary failure, and forensic seed-9707 run. Same code fingerprint and identical prediction prefix, together with the forensic update capture, locate this instance in the previously observed source-order-triggered BGD scale/gradient runaway. The Track A output lacks a pre-failure checkpoint, so its internal parameter maxima are inferred only through that matched trajectory. This supports retaining the result as an original-BGD numerical failure; changing eta, initial scale, clipping, or sampling would change the frozen protocol.


### Track A queue advancement and task-81 post-admission verification (2026-11-26 23:45 Asia/Kolkata)

The v2 audit at 23:43:26 reports 47 successful resumed tasks, 31 active workers, 192 waiting/retry tasks, and the same four prior-failure task IDs (39, 53, 54, 57). Including 90 prior terminal attempts, 137/360 roster attempts now have terminal outcomes; 223 remain active or waiting. The V100 showed 30,852 MiB used / 1,649 MiB free at 97% utilization. The manager launched capped task 81 when free memory was 1,649 MiB; its initialization event recorded 814 MiB process VRAM at 831 MiB host-free. A 20-second follow-up confirmed task 81 progressed from trace step 26 to 104, with 1,004 MiB currently attributed to its PID. Host free VRAM then measured 645 MiB, below the 1,500 MiB admission threshold. The manager and task remain live; no restart, plan, or admission-policy change was needed.


### Track A v2 paired queue audit and prior-art review (2026-11-26 23:50 Asia/Kolkata)

A fresh read-only audit of the frozen v2 resume queue confirms its 270-job plan SHA-256 remains fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It reports 48 successful tasks, 31 live workers, and 191 waiting including retries; six task IDs have failure history (39, 45, 53, 54, 57, 69). Including the 90 attempts terminal before this continuation, 138/360 roster attempts now have terminal outcomes and 222 remain active or awaiting success/retry. The queue supervisor is live and the GPU audit showed 669 MiB free, below the fixed 1,500 MiB admission threshold, so no additional job was launched. Existing live workers and checkpoints remain untouched.

A focused full-text primary-source review of Adams and MacKay BOCPD (arXiv:0710.3742) and Kirkpatrick et al. EWC (arXiv:1612.00796) was added to LITERATURE_EVIDENCE_MATRIX.md and PRIOR_ART_AND_NOVELTY_BOUNDARY.md. BOCPD establishes causal run-length filtering under a changepoint hazard; EWC establishes Fisher-weighted retention under sequential task structure. Their scopes and distinctions from detector-conditioned additive Q in Gaussian BGD are explicit. Both edits pass git diff --check; this is literature documentation, not empirical validation or a direct baseline run.


### Track A v2 monitoring and failure checkpoint audit (2026-11-27 00:01 Asia/Kolkata)

The v2 queue audit still reports 48 successful tasks, 31 active workers, and 191 waiting including retries, with failure history on tasks 39, 45, 53, 54, 57, and 69. The frozen 270-job resume plan hash is unchanged; with 90 earlier terminal attempts, 138/360 roster attempts have terminal outcomes and 222 remain active or waiting for success/retry. The v2 supervisor (PID 29220) is live; the older attempt-queue process (PID 6123) is stopped and was not resumed. GPU memory was 31,880 MiB used / 621 MiB free at 00:01:18, below the fixed admission threshold. A paired trace sample showed task 81 advance from step 4,429 to 4,503 in 20 seconds, confirming the saturated worker set is making progress.

Failure artifacts were read without modifying source, plans, checkpoints, or outputs. Task 45 is original BGD, pulse10-R0-strong, seed 9709; its last trace is step 10,006 with NLL 19.919 and its checkpoint trace watermark is step 10,000, where all model tensors are finite but the layer2 weight maximum is 748.58. Task 69 is pulse50-R0-strong, seed 9710; its last trace is step 9,990 with NLL 21.780, while its step-9,000 checkpoint is still finite with model-weight maximum 3.82. Task 57 is pulse200-R0-strong, seed 9709; its last trace is step 9,909 with NLL 24.609 and its step-9,000 checkpoint is finite with maximum model weight 3.58. Each logged failure occurs at detector observation of non-finite predictive surprise after these deteriorating predictions; the evidence does not locate a shared first invalid tensor or justify changing the frozen BGD settings. Their queued retries remain under the v2 manager policy. The legacy v1 status script undercounts current workers because it does not consume the v2 event ledger; current counts come from the v2 audit, which reconciles live PIDs to the frozen plan.


### Track A progress and VBS paper/code audit (2026-11-27 00:13 Asia/Kolkata)

The v2 audit at 00:13:34 reports 52 successful tasks, 31 active workers, and 187 waiting including retries on the unchanged 270-task plan hash. Nine task IDs have failure history: 39, 45, 53, 54, 57, 69, 86, 88, and 89. Including 90 terminal attempts before resumption, 142/360 roster attempts now have terminal outcomes; 218 remain active or waiting for success/retry. The v2 supervisor remains live. The V100 had 645 MiB free at 98% utilization, below the fixed 1,500 MiB admission threshold; no extra job could be admitted at this sample.

Tasks 86, 88, and 89 are three distinct frozen recurrence/transient outputs sharing training seed 9707. All three failed after 17 completed steps with the same non-finite predictive-surprise exception; each saved 16 rows and the final recorded NLL is 22.443. This is consistent with the already documented seed-9707 original-BGD runaway, not evidence of a detector-only or retry-resource defect. Their retry events are queued; the frozen seed/configuration was not changed.

The required Li et al. VBS paper and official implementation review is now in the literature matrix and novelty boundary. The official code was checked at commit e48456d852b51594a053ae5d7ed59684cb0f8eaf; the image setting's variance factor 1.5 is square-rooted before multiplying posterior standard deviations, consistent with the paper's beta=2/3 covariance expansion. Appendix B's negative result for additive broadening is recorded as a direct comparison requirement. The three document edits pass git diff --check. No VBS experiment or training-code change was made.


### Track A live progress verification (2026-11-27 00:20 Asia/Kolkata)

The v2 supervisor PID 29220 remains live. Its read-only roster audit at 00:19:58 reports 52 successful tasks, 31 active, and 187 waiting/retry on the unchanged 270-job plan; the nine failure-history task IDs remain 39, 45, 53, 54, 57, 69, 86, 88, and 89. With the 90 prior terminal attempts, 142/360 roster attempts have terminal outcomes and 218 still require success or retry. The V100 was at 31,880 MiB used / 621 MiB free / 99% utilization, so admission remained below the fixed 1,500 MiB threshold.

A paired 20-second trace check independently verified live training: source-plan rows 116 and 117 advanced from steps 2,724 to 2,841 and 2,529 to 2,659, respectively. Both PIDs were running. The scheduler event ledger timestamp did not change during this interval because no launch or finish event occurred; trace advancement confirms the campaign is not stalled.


### Frozen-roster and final-analysis readiness audit (2026-11-27 00:20 Asia/Kolkata)

The resume manifest verifies the frozen accounting: 335 original-plan rows plus 25 planned resource-retry outputs = 360 unique output paths, with 90 terminal attempts recorded before resumption and 270 frozen jobs in the resume queue. I independently reconciled the seven distinct plan files listed in the execution ledger: 928 plan rows collapse to exactly 360 unique output directories, with zero conflicting configurations for any repeated output path. The v3 source plan hash remains the manifest hash, and the active queue reports the same hash.

I inspected the Track A analyzer interface and merge logic without running analysis. It overlays the v1 and v2 handoff ledgers and writes a synthesized report, but its default output directory is a fixed historical path. That path is currently absent; after the frozen cohort is terminal, analysis should use a new named output directory to keep prior artifacts safe. This readiness check did not run tests, start training, or create analysis outputs.


### Track A v2 refill, repeated seed-9707 failures, and trace progress (2026-11-27 00:27 Asia/Kolkata)

Between the 00:24 and 00:27 audits the v2 manager increased successful jobs from 58 to 59, kept 31 verified active workers, and reduced waiting/retry from 184 to 180. With 90 pre-resume terminal attempts, 149/360 roster attempts now have terminal outcomes and 211 remain active or waiting for success/retry. The frozen queue hash is unchanged. GPU memory at 00:27:36 was 31,832 MiB used / 669 MiB free / 99% utilization; no additional slot met the 1,500 MiB threshold.

Tasks 93, 94, 95, 96, and 98 are distinct original-BGD recurrence/transient outputs, all with training seed 9707. Each failed after 17 completed steps with non-finite predictive surprise and exactly 16 saved metric rows. Their SHA-256 over step/NLL/accuracy/Brier rows is identical, and it also matches tasks 86, 88, and 89. The v2 ledger confirms attempt-2 retries are queued for all eight tasks. This repeated prefix matches the previously recorded seed-9707 instability; no frozen source or configuration changes were made.

A paired 20-second check showed source-plan rows 126 and 127 advance from steps 494 to 581 and 555 to 659. Both workers were live, and the subsequent queue audit reconciled to 31 active PIDs.


### Track A v2 live queue verification and worker trace sample (2026-11-27 00:31 Asia/Kolkata)

On MtechDEServer1, the read-only v2 audit reports the frozen plan hash `fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4`, 62 successful queue tasks, 31 active workers, and 177 waiting or retry-queued rows (270 total). The fifteen task IDs with recorded failure history are 39, 45, 51, 53, 54, 57, 69, 86, 88, 89, 93, 94, 95, 96, and 98. Including 90 terminal attempts from before queue resumption, the roster has 152/360 terminal attempts; 208 remain active or waiting for a terminal outcome. The v2 supervisor PID 29220 is live. The old queue dispatcher PID 6123 remains stopped (`T+`) and was not resumed. The V100 reports 31,832 MiB used / 669 MiB free / 99% utilization, below the fixed 1,500 MiB admission threshold.

A paired 20-second trace sample found 17 of the 31 live training processes advanced their saved prequential step; all 31 PIDs remained present. One just-finishing worker had written a summary before the supervisor reconciled its successful exit, and the subsequent audit increased successful tasks from 60 to 62 while restoring the active set to 31. The manager continues to refill only after a completion creates enough measured VRAM; the current free-memory sample admits no additional worker. No frozen plan, source, checkpoint, or training output was changed during this verification.


### Server-local proposal and recovery-ref search (2026-11-27 00:38 Asia/Kolkata)

A server-only filename search across `/home/anurag24092` (pruning Git internals, environments, caches, datasets, and generated results) found no proposal PDF/DOCX or file named for the November 5 Drift Dynamics proposal; matches were repository code/config/tests and `PROPOSAL_TRACEABILITY.md`. The checkout has only local `main` at `730e496` and `origin/main` at `6779b37`; no local `codex/mtech-verification-fixes` ref exists. The sole stash is `pre-bc-repair-campaign-20261119` and contains code/test edits rather than the proposal. The two local history bundles list the existing main snapshots, and the small unreachable Git object set did not expose a proposal document. A read-only HTTPS `git ls-remote` attempt for the historical branch failed because GitHub requested credentials; the configured SSH route has no usable key in this session. No refs, remotes, stash, or worktree files were changed. These checks narrow but do not eliminate the possibility that the proposal exists outside the searched server home or in an inaccessible private branch.


### Additional seed-9707 Track A failure-prefix reconciliation (2026-11-27 00:41 Asia/Kolkata)

The v2 ledger contains first-attempt scientific-numerical-failure finishes and queued attempt-2 retries for tasks 111 and 112. Their frozen outputs are source-plan indices 137 and 138, both training seed 9707; the run logs end in `FloatingPointError: Non-finite predictive surprise`. Each contains exactly 16 prequential rows, ending at step 16 with NLL 22.443111419677734, accuracy 0.109375, and Brier score 1.6765625476837158. I recomputed SHA-256 over the canonical `(step, prequential_nll, prequential_accuracy, prequential_brier)` prefix; it is `e59b02e4984cce3f2399ad9dd016431e9c4b6d0b3770cb363bd190439d1916de` for both. The same digest independently reproduces for tasks 86, 88, 89, 93, 94, 95, 96, and 98 and for `results/proposal_stationary_audit_9707`. These are ten distinct Track A outputs with the same first-16-step numerical trajectory, including both R=0 and R=50 configurations; they fail before the later scheduled drift can be evaluated. This strengthens the exact-seed instability evidence but does not identify a protocol-preserving repair or generalize stability beyond the tested source-order/RNG conditions. The frozen configs and training code were not changed.


### Expanded seed-9707 early-failure cohort across Track A conditions (2026-11-27 00:45 Asia/Kolkata)

At the 00:44:36 live audit, the v2 supervisor remained active on the unchanged 270-task hash with 70 successful tasks, 31 active workers, and 169 waiting/retry rows; the V100 had 669 MiB free, below the 1,500 MiB admission threshold. The older dispatcher remained stopped. Including the 90 pre-resume terminal attempts, 160 of the 360 roster outputs now have terminal results and 200 remain active or awaiting completion/retry.

I reconciled the newly recorded failures for queue tasks 111–122 to their frozen source-plan rows 137–148. All 12 are source-original BGD outputs with training seed 9707 and transformation seed 109707, and all fail at the seventeenth predictive observation after exactly 16 saved prequential rows. These are balanced-stream runs spanning rates R=0, 50, 200, 800, and 3200 and mild, medium, and strong severities. Every inspected run log ends with `FloatingPointError: Non-finite predictive surprise`. The 16-row canonical metric-prefix hash is identical (`e59b02e4984cce3f2399ad9dd016431e9c4b6d0b3770cb363bd190439d1916de`) across these 12 outputs and the eight earlier seed-9707 recurrence/transient outputs (tasks 86, 88, 89, 93, 94, 95, 96, 98), as well as the registered stationary audit. This is 20 distinct outputs sharing the same pre-drift trajectory across different later schedules. It reinforces the previously isolated exact-seed/source-order BGD instability; it does not establish a general failure probability or a protocol-preserving repair. The retry ledger remains authoritative, and frozen code/configurations and prior outputs remain untouched.


### Failed-output preservation and isolated fresh-path retry preparation (2026-11-27 00:57 Asia/Kolkata)

The `run-plan` retry path was inspected before the queued failures are retried. A failed run with an existing manifest but no training checkpoint is rejected before training (`Interrupted job without checkpoint`); a checkpointed resume validates and restores the committed trace prefixes, so rows written after the saved checkpoint can be replaced. To preserve the exact pre-retry evidence, I copied all 27 currently failure-associated Track A output directories to `results/research_recovery/track_a_attempt1_preserved_20261127/` and verified each copied file by byte length and SHA-256. The append-only preservation manifest is `track_a_attempt1_preserved_20261127_manifest.json`; it covers 130 files, including the seven existing training checkpoints for queue tasks 39, 45, 51, 53, 54, 57, and 69. No live task overlapped the failed-output set during the copy. The original outputs and checkpoints remain in place.

For the 20 checkpoint-free seed-9707 failures (queue tasks 86, 88, 89, 93–96, 98, and 111–122), I prepared a separate fresh-path replay plan at `track_a_no_checkpoint_retry_plan_20261127_v1.jsonl` with a lineage manifest. Every replay preserves the original frozen configuration except `output_dir`, points to a new attempt-specific destination, and uses the same training code fingerprint `6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa`. The 20-row plan passed the repository `read_plan` integrity checks; its SHA-256 is `bc685ca363608363403e46eadea30177af73c806bd77ce70c1d265765451d9c5`. It has not been launched; the active v2 supervisor still owns the frozen campaign queue. The frozen 270-task plan and training source were not edited.


### Track A v2 post-preservation queue check (2026-11-27 00:58 Asia/Kolkata)

The live audit at 00:58:21 IST confirms v2 supervisor PID 29220 remains active and the older dispatcher PID 6123 remains stopped. The frozen plan SHA-256 is unchanged. Successful queue tasks increased from 70 to 72; 31 active PIDs are reconciled and 167 tasks remain waiting or retry-queued. Including the 90 terminal attempts before resume, 162 of 360 roster outputs have terminal results and 198 remain active or waiting. The V100 reports 31,880 MiB used / 621 MiB free / 99% utilization, below the unchanged 1,500 MiB admission threshold. The supervisor continues to refill the 31-worker set. The failed-output archive and 20-row fresh-path replay plan were prepared without touching the running queue, original output directories, frozen plan, or training source.


### Persistent fresh-path replay handoff armed (2026-11-27 01:04 Asia/Kolkata)

The retry runner passed its server-side preflight: it verified the frozen queue hash, preserved-output manifest hash, 20-row retry-plan hash, parent-to-retry configs (output path is the only changed field), and unchanged training fingerprint. Its audit found the primary v2 supervisor/wrapper live, 31 original-plan training PIDs reconciled, and none of the 20 retry destinations present. I started persistent tmux session `bgd-track-a-no-checkpoint-retries` (runner PID 5096) in `wait-and-run` mode. It waits for the frozen supervisor to record `terminal(queue_left=0)`, verifies no original-plan workers remain, then runs the 20 isolated seed-9707 fresh-path replays under the measured 1,000 MiB/job + 500 MiB reserve policy and the established one-thread runtime. It has not launched any replay while the primary queue is active. The primary campaign itself remains active.


### Full ICLR 2024 adaptive Kalman prior-art review completed (2026-11-27)

On MtechDEServer1 I completed and recorded a full primary-source review of Titsias et al., *Kalman Filter for Online Classification of Non-Stationary Data* (ICLR 2024), covering the 19-page proceedings paper and appendices A-H. The official PDF SHA-256 is f5e578d0a6cf0064f50b079e6a407a389f0b067eee2f900977383bd41645eb7e; the extracted text is 1,237 lines / 11,495 words with SHA-256 35ce69755c0bd10104d61bfb6d06a9cffedc3ecb9a91829e48cd351b55e855be. The key equation couples mean contraction M^- = gamma M with isotropic process covariance A^- = gamma^2 A + (1-gamma^2) sigma_w^2 I; gamma is learned online from post-prediction predictive log probability with gamma=exp(-delta/2), delta>=0. Classification uses a shared covariance and Gaussian likelihood approximation for Kalman updates; predictive softmax probabilities use Monte Carlo. Benchmarks include chunk-10 task-agnostic Split-CIFAR-100 and chunk-128 chronological CLOC, with optional replay conditions. The paper's main reported target is online accuracy, not historical retention.

This is direct prior art for predictive-loss-adaptive Bayesian weight dynamics, including process-noise adaptation, and narrows the novelty boundary. Broad “surprise-driven diffusion” and “task-free adaptive process noise” claims are not defensible. The remaining candidate—external calibrated detector control of per-parameter additive Q in source-original diagonal BGD with independently matched global-Q controls—remains **NOVELTY_UNRESOLVED**; the paper neither tests this exact combination nor supplies retention evidence for this repo. Detailed equations, results, protocol caveats, and source links were appended to LITERATURE_EVIDENCE_MATRIX.md and the boundary update to PRIOR_ART_AND_NOVELTY_BOUNDARY.md. No experiments or code changes were made in this literature step.
### Track A threadcap campaign status and VRAM admission (2026-11-27 01:20 Asia/Kolkata)

A fresh server-side scheduler audit at 01:20:30 IST verifies the frozen 270-task queue hash remains fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It records 75 queue tasks successful, 31 active PIDs reconciled against run-plan processes, and 164 waiting/retry-queued; the 27 earlier numerical failures remain queued as failures, not counted as successes. Adding the 90 pre-resume terminal roster outputs gives 165/360 roster outputs with terminal outcomes and 195 active or awaiting a retry. The v2 supervisor/wrapper (PIDs 29220/29218) and the no-checkpoint replay watcher (PID 5096) are alive. The watcher has not launched its 20 fresh-path replays and continues to wait for queue_left=0 and no original-plan workers.

At the same interval, the scheduler reports 669 MiB free and nvidia-smi reports 723 MiB free (samples taken seconds apart), with 31,778 MiB used and 97% GPU utilization. The existing admission policy requires 1,500 MiB free before admitting another 1,000-MiB job while keeping a 500-MiB reserve. No additional job fits that measured-VRAM gate; all currently admitted slots are occupied. The unchanged scheduler continues to launch/refill after jobs finish. Do not duplicate or manually start retries while it owns the frozen queue.
### Track A status at 01:30 IST (2026-11-27)

The 01:30:40 IST scheduler audit confirms the frozen queue hash is unchanged and reports 76/270 resumed tasks successful, 31 active, and 163 waiting/retry-queued. Including 90 pre-resume terminal roster outputs, 166/360 have terminal outcomes and 194 remain active or awaiting work. The v2 supervisor and replay watcher remain live. Task 133 was admitted after a completion; the supervisor continues filling newly available slots.

The V100 reports 31,880 MiB used, 621 MiB free, and 99% utilization. This is below the 1,500-MiB job-plus-reserve admission threshold, so all 31 admitted workers remain the maximum safe concurrency under the frozen scheduler's measured-VRAM policy. The prior 01:20 sample showed one fewer successful task; this ten-minute count is a coarse completion interval, not a reliable steady-state rate.



### Track A post-authentication audit and second failure preservation (2026-11-27 06:08 Asia/Kolkata)

After Tailscale access returned, the live audit at 06:08:09 IST confirmed the v2 supervisor/wrapper PIDs 29220/29218 and fresh-path retry watcher PID 5096 are still alive. The frozen task-plan SHA-256 remains fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. Queue state: 163/270 successful, 31 active, 76 waiting/retry-queued. Including 90 terminal roster attempts before resume, 253/360 roster outputs have terminal outcomes and 107 remain active or awaiting work. The V100 reports 31,880 MiB used, 621 MiB free, and 96% utilization; the 31-worker set remains full and no further worker passes the 1,500-MiB admission threshold.

Twenty-two additional failed attempt-1 outputs appeared since the earlier preservation snapshot. I verified they were not in the live-worker set, then copied them before their frozen-queue retries. The new append-only archive is results/research_recovery/track_a_attempt1_late_preserved_20261127/ with manifest results/research_recovery/track_a_attempt1_late_preserved_20261127_manifest.json. It contains 111 byte-length/SHA-256-verified files from tasks 168-176, 216-227, and 231, including the saved checkpoint for task 231. The earlier 27-output archive is unchanged.

Failure reconciliation: 21 new seed-9707 outputs (tasks 168-176 and 216-227) fail at attempted step 17 after exactly 16 saved prequential rows with FloatingPointError: Non-finite predictive surprise. The canonical SHA-256 of the first 16 tuples (step, prequential_nll, prequential_accuracy, prequential_brier), serialized as sorted compact JSON followed by newline, is d72d39d265f126b15a216e5364cfa62151e5f74e6208fb452ea133e6a5994151 for all 21, and it also matches the earlier 20 seed-9707 outputs already reconciled in this ledger. This makes 41 condition-labeled outputs sharing the same pre-drift failure trajectory, not 41 independent seed failures.

Task 231 is seed 9708, switch-frequency K4-R0. It fails at attempted step 4018 with an invalid BGD posterior after 4,017 saved prequential rows. Its complete prequential.jsonl SHA-256 exactly matches results/original_bgd_balanced_reference/studies/fixed_hold/H4000-R0/none/seed_9708/prequential.jsonl (4,017 rows); the environment-truth files differ in metadata/length. This is a duplicate learner trajectory and failure, not an independent replication. The existing scheduler remains the only owner of its queued retry; no frozen plan, training source, or running job was changed during preservation or diagnosis.

### W-Diff primary-code cross-check (2026-11-27)

The official linked repository was cloned on MtechDEServer1 at commit 1e6c0d7d5739d117ea708f16cf390d115a945a59 and focused implementation/config files were inspected. Code verifies bounded historical-head/prototype queues, domain-wise classifier training, residual DDPM conditioning on historical heads and prototypes, and generated-head averaging. This is adjacent domain-incremental parameter-generation prior art, distinct from one BGD posterior with additive detector-controlled Q. The evidence matrix and novelty boundary were updated. No reproduction or experiment was run; full repository audit remains out of scope for this focused pass.

### Track A post-auth campaign audit (2026-11-27 06:20 IST)

The Mtech route is reachable again. At 06:19:48 IST the frozen 270-task queue hash remained fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4; 166 tasks were successful, 31 active, and 73 waiting including retries. Against the 06:08:09 snapshot, three additional tasks became successful. Including the 90 pre-resume terminal roster attempts, 256/360 roster outputs have terminal outcomes and 104 remain active or awaiting work. The inventory also classified tasks 53 and 54 as unsuccessful because their adopted v1 PIDs disappeared without finish events or completed summaries; their preserved manifests show no failure-log entry, but partial prequential/evaluation traces and checkpoints exist. Both outputs are listed in the earlier preservation archive manifest. These are execution-reconciliation cases awaiting frozen-queue rerun/validation, not established numerical failures.

The v2 supervisor and wrapper (PIDs 29220/29218) and isolated-replay watcher (PID 5096) remain alive. The watcher still owns the 20-row fresh-path replay plan and must not be duplicated. V100: 31,880 MiB used, 621 MiB free, 91% utilization. This remains below the 1,500-MiB admission threshold; the current 31 workers fill available safe concurrency. The frozen queue is not complete and no final scientific analysis is yet justified.

### Neural Network Diffusion primary-source review (2026-11-27)

Completed an extractable-text review of Wang et al., arXiv:2402.13144v3, including main text and appendices A-C (14-page PDF and text hashes documented in the evidence matrix). p-diff learns an offline latent diffusion distribution over selected parameters from task-trained checkpoints; it does not perform online BGD posterior diffusion. Broad weight-space parameter-generation novelty is narrowed. No code audit or reproduction was performed, paper extraction omitted some figure XObjects, and the reviewed text does not report seed-level uncertainty. The exact detector-controlled per-parameter Q contribution remains unresolved.

### p-diff official implementation cross-check (2026-11-27)

The official repository was reviewed at commit 0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36. Its CIFAR-100 scripts use the test split during checkpoint selection and final comparisons, although the paper calls results validation accuracy; a tracked log reports 201 generated models despite source config 200 and differs from paper Table 1 values. Exact paper-run revision/split provenance is unverified, so this is a reproducibility concern, not a claim that results are invalid. Details and inspected paths are in LITERATURE_EVIDENCE_MATRIX.md.

### Track A no-completion interval diagnosis (2026-11-27 06:32 IST)

The 06:29:53 and 06:30:02 IST audits both reported 166/270 queue successes, 31 active workers, and 73 waiting/retry rows (256/360 total roster outputs terminal when the 90 pre-resume outcomes are included). This is a 10-minute interval with no completed tasks. Targeted worker checks show the cohort is progressing rather than frozen: 31/31 PIDs exist, sampled workers use about 100% CPU, selected prequential traces advanced by roughly 200-260 rows over about 76 seconds, and trace/environment files had recent mtimes. V100 VRAM samples fluctuated between 621 MiB free / 91% utilization and a brief 4,982 MiB free / 37% utilization; an immediate follow-up returned to 621 MiB free, while 31 processes each held about 1,028 MiB. The supervisor remains alive and uses its frozen 1,000-MiB/job plus 500-MiB reserve threshold. The brief free-memory sample was not sustained admission headroom; no worker was added or stopped. Current workers have advanced to roughly 10.7K-19.3K of 20K prequential updates. Continue watching for completions and confirm the supervisor refills slots after a worker exits.

### Track A audit and preservation of newly failed retries (2026-11-27 06:42 IST)

The frozen queue hash remains fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. The 06:42:38 IST audit reports 169/270 successful, 31 active, and 70 waiting/retry rows. Including 90 pre-resume terminal attempts, 259/360 roster outputs have terminal outcomes and 101 remain active or awaiting work. The v2 supervisor/wrapper (PIDs 29220/29218) and isolated fresh-path watcher (PID 5096) remain alive. V100 shows 31,880 MiB used, 621 MiB free, 96% utilization; 31 workers remain at the measured admission limit.

Two newly failed attempt-1 outputs, tasks 240 and 243, were inactive and retry-queued but had not been relaunched at the preservation check. Before retry, I copied all six files from each output, including training checkpoints and failure/trace artifacts, to results/research_recovery/track_a_attempt1_late_preserved_20261127_v2/. The SHA-256/byte manifest is results/research_recovery/track_a_attempt1_late_preserved_20261127_v2_manifest.json (manifest SHA-256 8463771b2b0c46dbe8f10c8b07f6104b89763eec6cc4fd9316a6119f330ca473). The copies were verified against source hashes before any retry.

Both are original-BGD/no-Q seed-9709 rapid-switch, strong-severity runs at B=128; task 240 is K2/R0 and task 243 K4/R0. Each fails in optimizer finite-state validation with FloatingPointError: Invalid BGD posterior for parameter layer1.0.weight. The failure artifacts record completed_steps 6,679 and 4,012, while the preserved prequential traces contain 6,678 and 4,011 rows respectively. Their final saved prequential NLL values are 21.15 and 23.60. This is numerical failure in the source-original BGD baseline, not detector or Q behavior. A trace summary shows the final incomplete windows (678 rows for K2, 11 rows for K4) have sharply worse NLL than earlier windows; the exact posterior/gradient cause is not yet isolated. Retries remain under the frozen supervisor; no optimizer, stream, or plan was modified. Final Track A analysis remains premature.

### Track A audit and preservation of task 246 (2026-11-27 06:52 IST)

At 06:52:50 IST the frozen 270-task queue hash remained fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It reported 169 successful, 31 active, and 70 waiting (including retries); combined with 90 pre-resume terminal roster outputs, 259/360 attempts had terminal outcomes and 101 remained active or awaiting work. The supervisor and isolated-replay watcher were alive. V100 memory was 31,880 MiB used / 621 MiB free at 95% utilization, leaving no stable headroom under the frozen admission threshold. Task 246 newly failed on attempt 1. Its inactive output was preserved before retry/reuse in results/research_recovery/track_a_attempt1_late_preserved_20261127_v3/task_0246_attempt_01/; the manifest is track_a_attempt1_late_preserved_20261127_v3_manifest.json (SHA-256 3b6a491cdaad99a1d8d7d7062e4a445783bedfc6a338c4ad8292cca62b078ec5). The failure is a non-finite predictive surprise after 2,236 completed steps and 2,235 saved prequential rows. The checkpoint at stream cursor 2,000 is finite. The evidence narrows the failure to later updates but does not identify the causal update or mechanism. The frozen queue still owns retry and no scientific analysis is yet justified.

### Track A progress audit (2026-11-27 07:04 IST)

The frozen scheduler inventory at 07:04 IST still matched the 270-task plan hash fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4: 169 validated successes, 31 active, 70 waiting (52 failed tasks awaiting their frozen retry after fresh tasks), and 101/360 roster attempts without terminal outcomes. The supervisor (PID 29220) and isolated replay watcher (PID 5096) remained alive. V100 usage was 31,880 MiB with 621 MiB free and 93% utilization, below the frozen admission reserve. No scheduler finish had been appended since 06:45, but three sampled active workers were advancing: prequential row counts rose from 5,052/4,607/3,581 to 5,091/4,646/3,620 over about 13 seconds, with CPU counters advancing. This confirms slow ongoing work in the sample, not a frozen queue; no additional worker was admitted and no frozen run settings were changed.
EOF'

### Track A progress audit (2026-11-27 07:14 IST)

The frozen scheduler inventory at 07:14:29 IST still matched plan hash fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It reported 174 successful tasks, 31 active, and 65 waiting (52 failed tasks awaiting retry and 13 fresh tasks); 96/360 roster attempts remained active or awaiting work after including the 90 pre-resume terminal outcomes. Five successes (tasks 205-209) were recorded since the 07:04 audit; no new failure or retry event appeared in that interval. The supervisor (PID 29220) and isolated replay watcher (PID 5096) remained alive. V100 use was 31,832 MiB / 669 MiB free at 96% utilization, still below the frozen admission reserve. Continue with the frozen scheduler; no extra worker or configuration changes were made.

### Track A progress audit (2026-11-27 07:14 IST)

The frozen scheduler inventory at 07:14:29 IST still matched plan hash fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It reported 174 successful tasks, 31 active, and 65 waiting (52 failed tasks awaiting retry and 13 fresh tasks); 96/360 roster attempts remained active or awaiting work after including the 90 pre-resume terminal outcomes. Five successes (tasks 205-209) were recorded since the 07:04 audit; no new failure or retry event appeared in that interval. The supervisor (PID 29220) and isolated replay watcher (PID 5096) remained alive. V100 use was 31,832 MiB / 669 MiB free at 96% utilization, still below the frozen admission reserve. Continue with the frozen scheduler; no extra worker or configuration changes were made.

### Track A progress audit (2026-11-27 07:26 IST)

At 07:26:19 IST the frozen scheduler inventory still matched plan hash fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4. It reported 179 successful tasks, 31 active, and 60 waiting (52 failed tasks awaiting retry and 8 fresh tasks); 91/360 roster attempts remained active or awaiting work after including the 90 pre-resume terminal outcomes. Five additional successes (tasks 210-214) were recorded since 07:14; no new failure or retry event appeared in the interval. The supervisor and isolated replay watcher remained active at the prior process check. V100 use was 31,832 MiB / 669 MiB free at 92% utilization, below the frozen admission reserve. No extra worker or configuration changes were made.

### Track A frozen campaign terminal reconciliation (2026-11-27 11:34 IST)

The frozen v3 Track A continuation is terminal. Its plan hash remains `fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4`. The final scheduler event at 2026-11-27T02:57:14Z reports 270 continuation tasks finished: 215 validated successes, 55 failures, and zero active/waiting tasks. Including the 90 terminal outcomes from before continuation, the 360-attempt primary roster now has an outcome for every slot: 305 successes and 55 failures. This is terminal coverage, not 360 successful scientific runs. No old results or checkpoints were deleted.

The terminal failures were preserved before further diagnosis in `results/research_recovery/track_a_terminal_failures_preserved_20261127_v1/`; the archive has 343 files totaling 251,103,141 bytes. Its manifest is `results/research_recovery/track_a_terminal_failures_preserved_20261127_v1_manifest.json`, SHA-256 `a9259b18e189d9a2eb8cf5ae1512ed4852bebfa190da9e087cf1e8f6da7a65e0`. The frozen scheduler classified 42 failures as interrupted jobs without resumable checkpoints and 13 as numerical failures. These categories were audited rather than treated as independent scientific observations.

All 42 checkpointless jobs were given isolated fresh output paths while preserving their scientific configuration. The 20 v1 plus 22 v2 retries all failed numerically after exactly 16 saved prequential rows; all share the same canonical first-16-row trace hash `5f4fe9e0166237fc22c29effb082fc7a7f391326f96f4ecdab6a5574ccd0fb7e`. They are repeated realizations of one seed-9707 trajectory, not 42 independent failure cases. The 13 other failures remain preserved outcomes. The terminal queue was empty at the final audit; later isolated diagnosis runs are separate from the frozen roster.

### Follow-up numerical forensics (2026-11-27)

Isolated per-update telemetry was collected from three preserved source-original BGD failures without changing the experiment source or rewriting their original outputs. Seed 9707, task/source index 112, fails on the prediction following update 16: maximum posterior standard deviation grows from about `1.97e5` to `3.09e20`, maximum posterior mean reaches `3.19e21`, and the next prediction contains widespread non-finite logits/probabilities. Seed 9709 task 243, resumed from an immutable cursor-4,000 checkpoint in a separate directory, fails after 12 updates; maximum standard deviation grows from `5.61e14` to `2.5e33` and maximum mean reaches `2.56e34`. Seed 9709 task 45, resumed from a separate cursor-10,000 checkpoint, fails after six updates; maximum standard deviation grows from `1.74e7` to `8.45e23` and maximum mean reaches `5.23e25`.

In each forensic trace, many sampled curvature estimates are negative and the scale update has large positive `-asinh(std*h/2)` gains. This is direct evidence of posterior-scale runaway on these isolated paths and is consistent with the source-faithful BGD update. It does not establish a general failure rate or prove that all 55 roster failures share this mechanism. Preserve the original BGD semantics and report these failures rather than clipping, changing eta, or treating retried identical trajectories as independent evidence.

### Track A characterization analysis and classification correction (2026-11-27)

The provenance-aware Track A analyzer completed in results/research_recovery/track_a_analysis_20261127_v1/. Cross-checking its row-level failure artifacts revealed that the first analyzer version let some scheduler execution_failure labels override actual FloatingPointError artifacts. The original output is retained unchanged. The status classifier was corrected to prioritize an explicit numerical failure artifact, then resource evidence, while retaining scheduler fields separately; the relevant analyzer unit tests pass (8/8). The corrected analysis is in results/research_recovery/track_a_analysis_20261127_v2/.

The corrected output accounts for 360 planned output records: 249 completed_validated, 86 scientific_failure, and 25 resource_failure; there are no zero-valid-seed conditions, but all 67 planned conditions have fewer than their five planned seeds validated. The 86 failures include repeated condition labels sharing stream trajectories and must not be interpreted as 86 independent failure mechanisms. Across the 25 resource-failure source records, 25 explicit resource-retry records are present: 14 validated completions and 11 numerical failures (nine seed-9707 early failures and two invalid-posterior failures). The 42 retryable checkpointless cases also received 42 isolated fresh-path attempts; all failed on the same first-16-row seed-9707 trace. Thus every classified failure has an observed retry/diagnostic outcome, but retrying did not turn the numerical cases into valid scientific completions.

The analyzer is a source-original BGD characterization, not a BGD-versus-VG-BGD comparison. It validates run provenance and integrity, selects at most one completed trajectory per condition/development seed, and writes per-condition means/standard deviations plus sampled time series. Five development seeds are descriptive only; there are no confirmatory p-values. The incomplete five-seed coverage limits inferential claims and is recorded in the report. GPU campaign workers and the analyzer are terminal at this audit; the V100 is idle. The 360-slot roster has terminal outcomes, while scientific completion coverage is 249 validated records, not 360 successful runs.

### v5 diagnostic figure coverage extension (2026-11-27)

Added seven source-linked descriptive figures in results/research_recovery/v5_trace_figures_20261127_additional_v3/ and a reproducible generator at scripts/research_recovery/plot_v5_diagnostics_additional_20261127.py. The figures cover retention AUC trajectories, final forgetting by domain, posterior variance-ratio quantiles at final checkpoint, gate saturation over time, detector versus true drift, surprise over time, and retention versus cumulative Q. The manifest verifies 60 frozen source files and all seven generated image hashes. Together with the four earlier v5 figures, 17 of the 20 requested diagnostics are represented. Layer-wise Q, parameter-wise cumulative Q, and per-step gradient/update norm trajectories remain unavailable because the required telemetry was not recorded. These are B512 one-seed descriptive results and do not pass or replace the blocked B128 design.

### Track A recurrence, transient, and metric-coverage analysis (2026-11-27)

A second reproducible analysis summarizes the nested recurrence and transient metrics from the 249 selected validated condition-seed records. Its script is scripts/research_recovery/analyze_track_a_event_metrics_20261127.py and its outputs are in results/research_recovery/track_a_event_analysis_20261127_v2/. The report contains 75 recurrence-study event rows from 30 validated custom-visit conditions; all 30 include a return to a previously seen domain. Across those return events, accuracy changed by a mean 3.33 percentage points and median 1.85 points from immediately before return to the registered event-window endpoint (range 0.1 to 21.3 points). This indicates recovery in the tested windows, but cells share seeds and are descriptive, not IID or confirmatory.

There are 67 validated transient condition-seed records. Median maximum transient damage is 0.2 percentage points (mean 0.304, range 0 to 3.8); median time-weighted damage is 0.05 points. All 67 were already at the reference threshold before the return interval, so no post-return recovery latency is estimable from these outcomes. Final accuracy averaged 0.13 points above the pre-pulse reference (median +0.1 points; range -0.2 to +0.6). These are source-original BGD baseline findings and do not compare process-variance methods.

Independent adaptation targets were not supplied; adaptation latency remains unavailable. The BGD-only runs disable the detector, so detector rate-correlation fields are null and do not provide a detector calibration result. Across 249 selected completed records, final mean posterior standard-deviation values and plasticity ratios are summarized descriptively in the JSON, alongside NLL, accuracy, Brier score, ECE, forgetting, retention AUC, wall time, and peak allocated VRAM. Because all 67 planned conditions are below five-seed coverage and failures are correlated, these pooled summaries are not population estimates.

### Event-analysis provenance manifest (2026-11-27)

The event-analysis summary and CSVs were regenerated without changing their calculations at results/research_recovery/track_a_event_analysis_20261127_v3/. Its manifest at manifest.json binds the corrected Track A report, analysis script, three outputs, byte lengths, and SHA-256 hashes. All five source/output hash records verified with zero mismatches. This v3 artifact supersedes v2 for durable event-analysis provenance; the earlier v1 and v2 outputs remain preserved.

## Superseding final Track A reconciliation and proposal read (2026-11-27)

The earlier paragraphs above that say 305 successes/55 failures or 249 completed/86 scientific/25 resource failures are superseded. The full 360 planned output records comprise **249 validated completions and 111 failures**: 42 latest-attempt execution failures, 25 resource failures, and 44 scientific failures. The 90 pre-continuation outputs were 34 validated and 56 failed; the 270-job continuation had 215 validated and 55 failed. Forty-two checkpointless fresh-path diagnostics independently reproduced one seed-9707 numerical trajectory after 16 saved rows; these diagnostics are outside the frozen 360 records. Twenty-five resource retries yielded 14 validated completions, nine seed-9707 numerical failures, and two invalid-posterior failures. All 67 conditions have incomplete five-seed coverage; zero conditions have no valid seed. The 42 old `failure.json` artifacts attached to checkpointless terminal interruptions are historical; latest scheduler classification governs.

The 14-page November 5 proposal has now been read from the recovered PDF. See `PROPOSAL_READ_AND_ALIGNMENT_20261127.md`. The corrected, cleanly completed analyzer output is `results/research_recovery/track_a_analysis_20261127_v4/` with a verified 20-record input/output manifest. Event analysis v5 uses that report and has a verified five-record manifest. Both remain descriptive BGD-only analyses with no confirmatory p-values. The registered proposal B128 calibration remains failed; no primary VG-BGD comparison or optional H4 method comparison is authorized by these results.

### Final immutable-input provenance versions (2026-11-27)

The durable final outputs are Track A analyzer v5 and event analysis v6. Analyzer v5 uses `track_a_analysis_input_ledger_20261127_v1.json`, an immutable snapshot, preventing later result-hash updates in the campaign ledger from invalidating its input manifest. Its 20-record manifest and event v6 five-record manifest have been independently checked against on-disk SHA-256 and byte counts. Status remains 249 validated, 42 execution, 25 resource, and 44 scientific failures; 42 stale failure artifacts are marked historical. Event v6 contains 75 recurrence events (30 returning-domain events across 30 runs). Mean accuracy change over return windows is 0.0333 (median 0.0185); this is descriptive. Sixty-seven pulse records have median maximum transient damage 0.002 (mean 0.00304, range 0–0.038), and every record is already at its recovery reference before return, so post-return recovery latency cannot be estimated. No detector correlation or adaptation latency is available; original BGD runs disabled the detector and independent targets were not supplied. These event summaries do not test VG-BGD H4.

### Track A frozen-cohort reconciliation and current pipeline verify (2026-11-27 18:00 IST)

The 360-record Track A roster is terminal: 249 validated, 42 execution failures, 25 resource failures, and 44 scientific failures; no active or waiting jobs remain. All 67 planned conditions remain below five validated seeds. The 42 execution-failure records were already retried at fresh output paths; all 42 retries independently reproduce `FloatingPointError: Non-finite predictive surprise`, with identical first-16 prequential trace prefixes (SHA-256 `5f4fe9e0166237fc22c29effb082fc7a7f391326f96f4ecdab6a5574ccd0fb7e`). Repeating unchanged retries is not a repair. Prior outputs and checkpoints remain preserved.

The current descriptive report is `results/research_recovery/track_a_analysis_20261127_v6/`; its manifest verifies 20 input/script/output records. The matching event report is `results/research_recovery/track_a_event_analysis_20261127_v7/`; its manifest verifies 5 records. It contains 75 recurrence events (30 return events) and 67 transient records; all 67 were already at reference before return, so post-return recovery latency is not estimable. These are BGD-only descriptive summaries with incomplete seed coverage, not confirmatory comparisons.

A fresh receipt-producing pipeline verify passed on current HEAD `49795999b6eadfb4e17f53f6c52ed11cd806ac9c`: upstream integrity 23/23, FOO-VB 5/5, VBS 17/17, full pytest 960 passed, 19 synthetic integration smoke cases passed, and FOO-VB resume smoke reported `resume_exact=true`. The GPU is idle (Tesla V100 32 GB, 4 MiB used). Requirement audit remains structurally valid but incomplete: 150 mapping gaps and test-execution verification is false.

The official B128 calibration is still a failed scientific gate. Pilot, primary, and downstream stages remain not run; do not bypass the gate. The optional H4 work is not justified without a valid core comparison. The previously stale November 24 verify receipt was preserved as `results/research_pipeline/receipts/verify.stale-20261127T115208Z.json`; the current receipt is `results/research_pipeline/receipts/verify.json`.

### Track A frozen-cohort reconciliation and current pipeline verify (2026-11-27 18:00 IST)

The 360-record Track A roster is terminal: 249 validated, 42 execution failures, 25 resource failures, and 44 scientific failures; no active or waiting jobs remain. All 67 planned conditions remain below five validated seeds. The 42 execution-failure records were already retried at fresh output paths; all 42 retries independently reproduce `FloatingPointError: Non-finite predictive surprise`, with identical first-16 prequential trace prefixes (SHA-256 `5f4fe9e0166237fc22c29effb082fc7a7f391326f96f4ecdab6a5574ccd0fb7e`). Repeating unchanged retries is not a repair. Prior outputs and checkpoints remain preserved.

The current descriptive report is `results/research_recovery/track_a_analysis_20261127_v6/`; its manifest verifies 20 input/script/output records. The matching event report is `results/research_recovery/track_a_event_analysis_20261127_v7/`; its manifest verifies 5 records. It contains 75 recurrence events (30 return events) and 67 transient records; all 67 were already at reference before return, so post-return recovery latency is not estimable. These are BGD-only descriptive summaries with incomplete seed coverage, not confirmatory comparisons.

A fresh receipt-producing pipeline verify passed on current HEAD `49795999b6eadfb4e17f53f6c52ed11cd806ac9c`: upstream integrity 23/23, FOO-VB 5/5, VBS 17/17, full pytest 960 passed, 19 synthetic integration smoke cases passed, and FOO-VB resume smoke reported `resume_exact=true`. The GPU is idle (Tesla V100 32 GB, 4 MiB used). Requirement audit remains structurally valid but incomplete: 150 mapping gaps and test-execution verification is false.

The official B128 calibration is still a failed scientific gate. Pilot, primary, and downstream stages remain not run; do not bypass the gate. The optional H4 work is not justified without a valid core comparison. The previously stale November 24 verify receipt was preserved as `results/research_pipeline/receipts/verify.stale-20261127T115208Z.json`; the current receipt is `results/research_pipeline/receipts/verify.json`.

### Versioned calibration checkpoint recovery (2026-11-27)

The formal `pipeline-run --stage calibrate` initially stopped because the old completed stationary-calibration output lacked the final checkpoint required by `validate_run`. Five old completed outputs had the same missing-checkpoint problem. I preserved those outputs and produced six fresh outputs using copied registered configs with only `output_dir` changed. All five completed reruns (seeds 9701, 9703, 9704, 9705, 9706) validate with final checkpoint attestations, and their prequential, environment-truth, and evaluation traces are byte-identical to their preserved originals.

The fresh seed-9707 run again failed at update 17 with `FloatingPointError: Nonfinite prequential surprise`; all three traces are byte-identical to the original failure. CUSUM normalization and threshold selection completed from the fresh calibration/holdout runs: selected kappa 1.5, 2 alarms across 3,000 stationary holdout steps (0.833 per 1,000 eligible updates), and active fraction 0.0404. This is threshold-selection evidence only. The independent audit was attempted with the fresh 9706/9707 runs and failed because 9707 has no completed summary and the required two full runs / 2,000 updates are unavailable. Calibration remains failed; no pilot, primary, or H4 stage proceeds.

Evidence and hashes are recorded in `results/research_recovery/calibration_checkpoint_recovery_v1_plan.json`, `calibration_checkpoint_recovery_v1_results.json`, `calibration_checkpoint_recovery_v1_cusum.json`, the independent-audit log, and the campaign execution ledger. Current pipeline status still reports `verify=passed`, `calibrate=not_run` because no successful calibration receipt exists, and all downstream stages `not_run`. The GPU is idle.


### Auxiliary pre-primary Gaussian sanity suite (2026-11-27)

A gate-independent, original-BGD-only sanity suite completed on MtechDEServer1. The immutable plan contains 100 jobs; the terminal scheduler event records 100 finished, zero nonzero exits, zero scientific numerical failures, an empty queue, and no halt reason. Independent repository validation accepted all 100 outputs with source fingerprints matching the current source. The VRAM-admitted scheduler reached 31 concurrent jobs. Plan, event ledger, per-job logs, and validation receipt are preserved at `results/research_recovery/preprimary_gaussian_sanity_20261127.jsonl`, `results/research_recovery/gaussian_vram_scheduler_events_20261127.jsonl`, `results/research_recovery/gaussian_vram_scheduler_logs_20261127/`, and `results/research_recovery/preprimary_gaussian_integrity_100_20261127.json`.

The balanced grid has 4 transition rates (0, 50, 200, 800) x 4 Gaussian shift magnitudes (0.5, 1, 2, 4) x 5 seeds, plus 15 stationary-noise controls and 5 stationary-chunk controls. Every balanced run has 20,000 updates and exactly 512,000 examples per domain. Descriptive analysis and hashed artifacts are in `results/research_recovery/preprimary_gaussian_analysis_20261127_v2/`; it reports magnitude-associated degradation, little observed rate effect in this limited grid, 56 alarms and 8 stable false alarms over 1,503,840 stable updates in the balanced grid, and no stable false alarms in the stationary controls. These are descriptive BGD-only findings, not confirmatory inference. The proposal R=3200 condition is absent. This suite does not calibrate the detector, compare VG-BGD, or satisfy any primary/H4 gate. The original B128 calibration still fails: seed 9707 reproduces nonfinite prequential surprise at update 17, and the independent audit lacks two complete runs / 2,000 updates. Do not advance gated stages on this evidence.


### Server-wide verification and coverage audit (2026-11-27 23:47 IST)

On MtechDEServer1 at HEAD `49795999b6eadfb4e17f53f6c52ed11cd806ac9c` on `main`, `python -m compileall -q src tests scripts` passed and the complete pytest suite passed twice (960 tests each; durable second-run output is `results/research_recovery/server_verification_20261127.log`). `scripts/run_source_first_pipeline.sh verify` passed its source parity checks (23/23, 5/5, and 17/17 files), 19 synthetic integration cases, and the FOO-VB CPU smoke/resume check (`resume_exact=true`). These smoke/integration results are software verification, not scientific GPU evidence.

The generated requirement audit is structurally valid but incomplete: 181 roadmap tasks, 77 source mappings, 37 test mappings, 31 tasks mapped to both, 150 mapping gaps, and no test-execution or research-hardware evidence linked by the audit. The separate logged pytest execution does not automatically close those task-level mappings. Full details and bound artifact hashes are in `results/research_recovery/server_verification_receipt_20261127.json` (SHA-256 `1cdd489dc003cea2499dde77b31996a7f0b1e5ec95a63572b053cb3d11bcff60`). The required B128 detector-calibration gate remains failed; no primary VG-BGD or H4 conclusions are valid.


### Paired Track A seed expansion launch (2026-11-28)

This separately registered expansion adds five independent seeds (9711-9715) across all 67 frozen Track A conditions, 335 original-BGD jobs total. It preserves the original 360-slot roster and all prior outputs. The source-plan templates agree on all non-seed configuration fields for each condition; only seed, stream training seed, transformation seed, and isolated output path changed. Plan: `results/research_recovery/track_a_supplemental_seed_expansion_20261127.jsonl` (SHA-256 `c9ce8f3f4eeb602a9ecfae2b65e5b9803f8f0be6b8aee5bb79f558784ec078ff`); manifest: `results/research_recovery/track_a_supplemental_seed_expansion_20261127_manifest.json`; preflight passed 335/335; all 5 data groups verified with downloads disabled; 67 schedules were frozen and independently verified.

The persistent VRAM-only scheduler is running in tmux session `tracka-seed-expansion-20261127` on MtechDEServer1. Its per-job 1,100 MiB measured admission estimate and 1,500 MiB free-headroom reserve match the previously exercised scheduler; it initializes each admitted process before further admission. At the first audit it had begun admitting jobs 0-5; no finish or failure event had yet been recorded. Events and per-job logs are in `results/research_recovery/track_a_supplemental_seed_expansion_20261127_events.jsonl` and `results/research_recovery/track_a_supplemental_seed_expansion_20261127_logs/`. This is a transparent supplementary seed cohort, not a replacement of failed roster outcomes and not a VG-BGD comparison. The B128 calibration gate remains failed.


### Supplemental seed campaign runtime audit and verify deferral (2026-11-28 00:33 IST)

The live MtechDEServer1 seed-expansion scheduler had admitted 30/335 jobs, with no finished jobs and 305 unlaunched. All 30 had initialized; the V100 showed 30,828 MiB used and 1,673 MiB free, so the 1,500 MiB reserve prevented another admission. Five inspected runs had saved checkpoints and between 1,568 and 2,286 prequential rows after about 31 minutes; no failure was recorded. The server load average was 325 on 40 online CPUs, with 228 logged-in users, GPU utilization 6%, and each inspected worker showed 62 threads and roughly 1.4-1.9 CPU cores of usage. This indicates severe shared-host CPU contention; the VRAM scheduler is already at its safe measured-memory limit. Active job configurations and checkpoints were left untouched.

A formal `pipeline-run --stage verify` attempt was interrupted at 7% after the full 960-test suite had already passed twice in the durable 2026-11-27 verification log. At the time, shared CPU load was above 300 and the 30 GPU workers were advancing. The test process was terminated to return CPU to the ongoing mandatory campaign; no training worker was stopped. The old incompatible verify receipt remains preserved at `results/research_recovery/verify_receipt_preserved_20261128.json` and `results/research_pipeline/receipts/verify.stale_20261128.json`; a current formal stage receipt has not been produced. Refresh it when it can be done without materially competing with the long-running campaign.


### Seed expansion early checkpoint audit (2026-11-28 00:35 IST)

The read-only campaign status utility is `scripts/research_recovery/status_track_a_seed_expansion_20261127.py`. At 00:35 IST it reported 30 launched, 0 finished, 30 active, 305 queued; inspected active traces ranged from 542 to 2,364 recorded steps, with checkpoint files present for 20/30 inspected jobs. V100 use was 30,852 MiB, free memory 1,649 MiB, utilization 27%. No scheduler finish or failure event was recorded. The per-job trace and checkpoint state is reported by the utility without changing outputs.


### Seed expansion analyzer and pooled provenance audit (2026-11-28)

A fail-closed post-run analyzer is prepared at `scripts/research_recovery/analyze_track_a_seed_expansion_20261127.py` (SHA-256 `a78da45c0ac51b9eac6769b088eb21cdcf20176a819b6572c80b10b5f91b5cc6`). It requires terminal scheduler coverage, one launch/finish per planned index, validates every successful output with `read_plan()` and `validate_run()`, requires the current code fingerprint, and preserves all failures. It generates new-cohort summaries for all 67 conditions plus a pooled one-row-per-condition-seed table against Track A v6. It compiled successfully and rejected analysis before the scheduler had a terminal event without creating output. Its prior-v6 guard has now verified the v6 input/output hashes and analyzer hash: 360 planned records, 249 validated condition-seed records, 42 execution failures, 25 resource failures, 44 scientific failures.


### Seed expansion monitoring snapshot (2026-11-28 00:48 IST)

At 00:48 IST the persistent scheduler was live with 30 jobs admitted, zero finishes, zero failures, and 305 queued. All 30 active outputs had a checkpoint; recorded progress ranged from 1,000 to 2,945 minibatches (median 1,717.5). V100 memory use was 30,852 MiB of 32,768 MiB, with 1,649 MiB free and 25% GPU utilization. No retry or configuration change was indicated.


### Shared CPU contention diagnostic (2026-11-28 00:50 IST)

A targeted five-sample GPU monitor and CPU snapshot found V100 SM utilization from 14% to 27%, 30,852 MiB VRAM used, and 1,649 MiB free. The shared host had load average 320.79 on 40 CPUs and 228 logged-in users. Inspected training workers each had 62 OS threads and used 1.5-1.74 CPU cores. All 30 current jobs remained admitted under the VRAM reserve; no completion or failure had been reported. This confirms shared CPU contention as a throughput limit. Changing active worker affinity/threading would alter live runtime state without a measured safe improvement, so the frozen jobs and VRAM admission rule remain unchanged while further throughput evidence is gathered.

### Seed expansion progress snapshot (2026-11-28 00:57 IST)

The persistent dispatcher remains live with 30/335 jobs admitted, 305 queued, zero terminal finishes, and zero failures. All 30 active outputs have checkpoints. Progress increased from the 00:53 snapshot to a min/median/max of 1,325/2,097.5/3,325 completed minibatches at 00:57. V100 use remained 30,852/32,768 MiB with 1,649 MiB free (23% utilization). Each worker used 1,028 MiB in the GPU process list; the dispatcher requires an estimated 1,100 MiB per new job plus 1,500 MiB free reserve, so it correctly held further admission. The shared host had 227 logged-in users and load average above 320 in the adjacent 00:53 sample. No worker or frozen plan setting was changed.

### Shared-GPU admission check (2026-11-28 01:07 IST)

All 30 campaign workers remained active with checkpoints and advancing traces; no finishes or failures were recorded. V100 usage increased to 32,340 MiB / 32,768 MiB, leaving 161 MiB free. The process list showed a separate 1,488 MiB allocation in addition to the 30 campaign workers (1,028 MiB each). The scheduler 1,500 MiB reserve therefore prevented another admission under actual shared-GPU conditions. No external process or campaign worker was changed.

### Seed expansion progress and shared-GPU snapshot (2026-11-28 01:13 IST)

The dispatcher remained live with 30/335 jobs admitted, 305 queued, zero finishes, zero failures, and all 30 active outputs checkpointed. Progress was min/median/max 1,854/2,659/4,000 steps. V100 use was 32,406/32,768 MiB, with 95 MiB free and 57% utilization. The separate GPU process had grown to 1,554 MiB. The configured 1,500 MiB reserve correctly prevented another admission. No worker or external process was changed.

### Seed expansion progress snapshot (2026-11-28 01:19 IST)

The persistent dispatcher remained live: 30/335 jobs admitted, 305 queued, zero finishes, zero failures, and all 30 active jobs checkpointed. Progress reached min/median/max 2,052/2,880/4,247 steps. V100 use was 32,426/32,768 MiB with 75 MiB free (38% utilization); the queue remained held by the measured free-memory threshold. No launch, worker, or scientific configuration changes occurred.

### Seed expansion live check (2026-11-28 01:31 IST)

The same tmux dispatcher remained live with 30 active and checkpointed jobs, 305 unlaunched, and zero finishes/failures. Steps reached min/median/max 2,468/3,338/4,763. V100 use remained 32,438 MiB with 63 MiB free. The scheduler continued to hold admissions under its live VRAM threshold.

### Queue-order versus within-batch mixing diagnostic update (2026-11-28)

The previously listed separation of DomainQueue example order from within-batch mixing is now complete in the frozen exploratory 2x2 at calibration_stream_seed_components_manifest_20261124.json. With initialization and posterior RNG seeds fixed at 9707, queue-order seed 9706 completed and validated at both mix seeds (9706 and 9707); queue-order seed 9707 failed numerically at step 17 at both mix seeds. The per-cell outputs were independently validated where successful; plan/config and worker hashes are bound in the manifest. This isolates the observed failure to the example queue order in this exact one-seed stationary audit, not the within-batch permutation. It does not estimate failure probability or pass formal calibration. No validated protocol-preserving fix has been found; therefore reproducing the registered audit after a valid fix remains outstanding and gated pilot/primary work remains unauthorized.

### Seed expansion live check (2026-11-28 01:40 IST)

The tmux dispatcher remained live at 30 active / 335 planned, with 305 unlaunched and no terminal finish or failure. All active jobs had checkpoints. Progress reached min/median/max 2,763/3,594/5,117 steps. V100 use was 32,440 MiB with 61 MiB free; the dispatcher continued to hold admission based on measured VRAM.

### Automatic post-campaign analysis handoff (2026-11-28)

A lightweight tmux watcher was started in tracka-analysis-watch-20261128. It polls the append-only event ledger and invokes the existing fail-closed analyzer only when all 335 jobs have finished, the queue is empty, and the scheduler has no halt reason. It records an analysis result or a handoff-required event in results/research_recovery/track_a_supplemental_seed_expansion_20261127_analysis_watcher.log. It does not alter the plan or active jobs. Watcher script SHA-256 is recorded in the campaign manifest.

### Seed expansion live check (2026-11-28 01:46 IST)

The dispatcher and post-campaign watcher were both present in tmux. The expansion remained 30 active / 335 planned, with 305 unlaunched and zero finishes/failures; all active jobs had checkpoints. Steps were min/median/max 2,958/3,789/5,364. V100 use was 32,440 MiB with 61 MiB free. The proposal requirement audit was updated separately in PROPOSAL_TRACEABILITY.md.

### Shared-host throughput diagnostic (2026-11-28 01:52 IST)

A second resource sample found 40 online CPUs, load averages 315.11/322.73/324.44, 229 logged-in users, 33 GiB available RAM, and 1.2 GiB swap used. All 30 active campaign workers remained present; each had 62 OS threads and sampled CPU use of 116-160% (about 1.2-1.6 CPU cores). Five GPU utilization samples ranged from 14% to 50%. This confirms heavy shared-host contention alongside near-full VRAM. No thread, worker, or scientific settings were changed because this was not an isolated throughput experiment and changing runtime settings mid-cohort would weaken comparability.

### Low-frequency progress recorder (2026-11-28)

A persistent tmux monitor, tracka-progress-monitor-20261128, now calls the existing status utility every 600 seconds and appends JSON snapshots to results/research_recovery/track_a_supplemental_seed_expansion_20261127_monitor.jsonl. It stops after observing a terminal scheduler event. This records campaign progress and VRAM at a low frequency without changing the frozen plan or training workers. Its path and SHA-256 are in the campaign manifest.

### Seed expansion monitor snapshot (2026-11-28 01:55 IST)

At 2026-11-28T01:55:51+0530, the scheduler had 30 active jobs, all checkpointed, 305 queued, and no finishes or failures. Progress was min/median/max 3286/4013.0/5763 steps. V100 use was 32440/32768 MiB with 61 MiB free.

### Seed expansion milestone (2026-11-28 09:32 IST)

The dispatcher remains live and is rolling forward under VRAM admission. Ten jobs have zero-exit finish events (indices 0, 1, 2, 5, 7, 16, 17, 20, 24, 25); no nonzero finish events are recorded. It has launched 40 of 335 jobs, with 30 active and 295 not yet launched. At 09:32 IST all active jobs had checkpoints; steps were min/median/max 1,893/17,821.5/19,906. V100 use was 30,852/32,768 MiB with 1,649 MiB free. An independent low-priority validate_run pass over the ten zero-exit outputs is in progress; therefore these are not yet counted as validated results.

### Seed expansion rolling-admission update (2026-11-28 09:37 IST)

At 09:37 IST the scheduler had 11 zero-exit finishes (indices 0, 1, 2, 3, 5, 7, 16, 17, 20, 24, 25), 30 active, 294 unlaunched, and no nonzero finish events. It launched index 40 after a completion; that new job was at step 13, before its first 1,000-step checkpoint, while the other 29 active jobs had checkpoints. V100 had 1,673 MiB free. The low-priority validator over the earlier ten completions remained in progress.

### Seed expansion admission update (2026-11-28 09:40 IST)

Index 4 finished with exit code 0 at 09:40 IST and the VRAM scheduler admitted index 41 with 2,701 MiB free. At the concurrent status sample, the campaign had 11 zero-exit completions, 30 active, 294 queued, and zero failure events. Index 41 had only 117 trace rows and no checkpoint yet because it had just started; the other 29 active jobs had checkpoints. The validator process for the first ten zero-exit outputs was still running at low priority (PID 26895, elapsed 06:22).

### Seed expansion live check (2026-11-28 09:47 IST)

At 09:47:52 IST the frozen dispatcher remained live with 42/335 launched, 30 active, 293 queued, and 12 zero-exit finishes. No nonzero finish events were recorded. Active checkpoints covered 28 jobs; two newly admitted workers had not yet reached their first checkpoint. Step counts among readable active checkpoints were min/median/max 221/18,136.5/19,880. V100 usage was 30,804/32,768 MiB (1,697 MiB free; 10% utilization), below the dispatcher's 2,600 MiB admission threshold. A contemporaneous shared-host sample showed 40 CPUs and load average 338.27; campaign workers each had 62 OS threads. This is consistent with severe shared CPU contention, but no runtime/thread settings were changed. The earlier low-priority validation process ended without captured output and is not counted as validation evidence; the fail-closed terminal analyzer remains authoritative.

### Seed expansion live check (2026-11-28 09:53 IST)

At 09:53:01 IST the dispatcher had recorded 13 zero-exit finishes, 43 launches, 30 active jobs, and 292 queued jobs; no nonzero exits were recorded. Twenty-seven active jobs had checkpoints. Checkpoint progress was min/median/max 403/18,247/19,906. V100 usage was 30,268/32,768 MiB with 2,233 MiB free (8% utilization), still below the 2,600 MiB admission threshold. The additional completion allowed one queued job to start; current training work remains unchanged.

### Seed expansion VRAM and progress check (2026-11-28 09:55 IST)

At 09:55:08 IST, 13 jobs had exited successfully, 30 were active, 292 remained queued, and no failures were recorded. Checkpoint progress among active jobs was min/median/max 52/17,030/19,971, with 27 checkpoints present and three newly active outputs not yet checkpointed. GPU memory was 32,292/32,768 MiB used (209 MiB free; 24% utilization). The process table showed the 30 campaign workers plus a separate 1,488 MiB allocation from a FedQCL environment; that external process was left untouched. The VRAM scheduler therefore had no safe admission headroom.

### Seed expansion progress and VRAM gate (2026-11-28 09:59 IST)

At 09:59:22 IST, 16 of 335 jobs had exited successfully, 44 had been launched, 28 were active, and 291 remained queued. No nonzero exits were recorded. Twenty-four active outputs had checkpoints; active progress was min/median/max 13/10,860.5/19,906. The latest GPU sample showed 30,290/32,768 MiB used, 2,211 MiB free, and 23% utilization. The independent 1,488 MiB FedQCL process remained present. The dispatcher admitted index 43 when measured free memory reached 3,269 MiB; after initialization and subsequent completion, free memory fell below its 2,600 MiB threshold, so the queue is held safely.

### Seed expansion progress check (2026-11-28 10:02 IST)

At 10:02:10 IST, the same 28 jobs remained active, with 16 zero-exit completions, 291 queued, and no failures. Checkpoints were present for 24 active jobs; their progress was min/median/max 117/10,946.5/20,000. GPU use remained 30,290/32,768 MiB with 2,211 MiB free; utilization sampled at 40%. The 10:00:41 monitor snapshot corroborated 16 completions, 28 active jobs, and 291 queued. Scheduler, progress monitor, and completion watcher processes were all present.

### Seed expansion rolling progress check (2026-11-28 10:04 IST)

At 10:04:53 IST, 19 of 335 jobs had exited successfully, 47 had been launched, 28 were active, and 288 remained queued. No failures were recorded. The status utility found 21 active checkpoints and progress min/median/max 13/5,737/19,971. V100 use was 29,214/32,768 MiB, with 3,287 MiB free (13% utilization); the live dispatcher continued using its 2,600 MiB threshold. The event tail confirmed recent successful completion of indices 18 and 26 and launch of indices 45 and 46; no terminal event was present.

### Seed expansion rolling progress check (2026-11-28 10:07 IST)

At 10:07:16 IST, 21 of 335 jobs had exited successfully, 49 jobs had been launched, 28 were active, and 286 remained queued. No failures or terminal event were present. Twenty active outputs had checkpoints; progress was min/median/max 78/5,136.5/19,997. V100 use was 29,202/32,768 MiB, with 3,299 MiB free (33% utilization). The event ledger shows rolling admissions through index 48 under the 2,600 MiB measured-free threshold.

### Seed expansion rolling progress check (2026-11-28 10:08 IST)

At 10:08:26 IST, 22 of 335 jobs had exited successfully, 50 had been launched, 28 were active, and 285 remained queued. No failures or terminal event were present. Nineteen active outputs had checkpoints; progress was min/median/max 13/4,169/19,568. V100 use was 29,178/32,768 MiB with 3,323 MiB free (7% utilization). The event ledger records successful completion of index 29 and launch of index 49; the dispatcher continues rolling forward under measured VRAM admission.

### Seed expansion live check (2026-11-28 10:09 IST)

At 10:09:26 IST, the campaign had 22 zero-exit finishes, 50 launches, 28 active jobs, and 285 queued jobs; no failures or terminal event were recorded. Twenty active jobs had checkpoints; progress was min/median/max 52/4,195/19,607. V100 use was 30,182/32,768 MiB, with 2,319 MiB free (20% utilization). Index 49 initialized at 710 MiB process VRAM, with 2,607 MiB free at that event; the latest GPU sample was below the dispatcher's 2,600 MiB admission threshold, so no additional launch was admitted.

### Seed expansion monitored progress check (2026-11-28 10:11 IST)

At 10:11:56 IST, 22 jobs had exited successfully, 28 remained active, and 285 were queued; the event ledger contained no nonzero exits. The 10:10:57 monitor independently recorded the same counts. Active checkpoint progress at the direct status sample was min/median/max 91/4,247/19,711, with 20 checkpointed workers and eight not yet checkpointed. V100 use was 30,224/32,768 MiB (2,277 MiB free; 40% utilization), below the 2,600 MiB admission threshold.

### Seed expansion progress and no-failure check (2026-11-28 10:14 IST)

At 10:14:23 IST, the frozen dispatcher remained live with 22 successful exits, 28 active jobs, and 285 queued. The event ledger contained no nonzero worker exits or terminal event. Twenty active jobs had checkpoints; steps were min/median/max 195/4,299/19,802. V100 use was 30,226/32,768 MiB, with 2,275 MiB free (16% utilization), below the dispatcher threshold. Progress is ongoing, but no new completion occurred during this interval.

### Seed expansion progress check (2026-11-28 10:17 IST)

At 10:17 IST, all 50 launched jobs remained accounted for: 22 successful exits, 28 active, and 285 queued; there were no failure events or terminal event. Active checkpoints were present for 20 jobs; progress was min/median/max 299/4,357.5/19,906. V100 use was 30,274/32,768 MiB, with 2,227 MiB free (15% utilization), below the 2,600 MiB admission threshold.

### Seed expansion live progress check (2026-11-28 10:19 IST)

At 10:19:26 IST, 22 jobs had exited successfully, 28 remained active, and 285 were queued. The event ledger contained 22 finish events, all return code 0; there was no terminal event. Twenty active jobs had checkpoints with progress min/median/max 390/4,409.5/20,000. V100 use was 30,298/32,768 MiB, with 2,203 MiB free (15% utilization), below the 2,600 MiB admission threshold.

### Seed expansion rolling progress check (2026-11-28 10:21 IST)

At 10:21:07 IST, 23 jobs had exited successfully, 51 had been launched, 28 were active, and 284 remained queued. No nonzero worker exits or terminal event were recorded. Twenty active jobs had checkpoints; steps were min/median/max 455/4,442/19,997. The 10:21:08 monitor snapshot corroborated these counts. V100 use was 30,334/32,768 MiB, leaving 2,167 MiB free (41% utilization). Index 50 initialized at 732 MiB process VRAM while free memory was 2,459 MiB, below the 2,600 MiB threshold; additional admissions are held.

### Seed expansion rolling progress check (2026-11-28 10:25 IST)

At 10:25:06 IST, 25 jobs had exited successfully, 53 had been launched, 28 were active, and 282 remained queued. No failures or terminal event were recorded. Nineteen active outputs had checkpoints; progress was min/median/max 26/3,678.5/19,620. V100 use was 30,310/32,768 MiB (2,191 MiB free; 25% utilization), below the 2,600 MiB admission threshold. Index 52 had initialized at 778 MiB process VRAM; no retry or scientific setting change was needed.

### Seed expansion progress check (2026-11-28 10:27 IST)

At 10:27:30 IST, the scheduler remained live with 25 successful exits, 28 active workers, and 282 queued jobs. No failures or terminal event were recorded. Nineteen active outputs had checkpoints; progress was min/median/max 117/3,730.5/19,711. V100 use was 30,310/32,768 MiB, leaving 2,191 MiB free. The queue remained held below the configured 2,600 MiB admission threshold.

### Seed expansion monitor confirmation (2026-11-28 10:31 IST)

At 10:31:31 IST, the live status utility reported 25 successful exits, 28 active workers, and 282 queued jobs. No failures or terminal event were present. Checkpoints were present for 22 active workers (six outputs had not reached a checkpoint); progress was min/median/max 286/3,808.5/19,867. The monitor wrote an independent snapshot at 10:31:19 with matching counts and 22 checkpointed workers. V100 use was 30,310/32,768 MiB, leaving 2,191 MiB free; no new launch fit the configured threshold.

### Seed expansion progress and integrity check (2026-11-28 10:33 IST)

At 10:33:27 IST, 25 of 335 jobs had exited successfully, 28 were active, and 282 were queued. No nonzero finish events or terminal event were present. Checkpoints were present for 23 active jobs; progress was min/median/max 364/3,860.5/19,945. V100 use was 30,334/32,768 MiB, leaving 2,167 MiB free (35% utilization), below the 2,600 MiB threshold. This confirms continued worker progress without a new completion during the interval.

### Seed expansion rolling progress check (2026-11-28 10:36 IST)

At 10:36:55 IST, 27 jobs had exited successfully, 55 had been launched, 28 were active, and 280 remained queued. No failures or terminal event were present. Twenty-three active outputs had checkpoints; progress was min/median/max 13/2,221/19,932. V100 use was 29,332/32,768 MiB, with 3,169 MiB free at the status sample. Index 54 subsequently initialized at 720 MiB process VRAM, reducing free memory to 2,437 MiB, below the 2,600 MiB admission threshold.

### Seed expansion monitor and status confirmation (2026-11-28 10:41 IST)

At 10:41:58 IST, 28 of 335 jobs had exited successfully, 28 were active, and 279 remained queued. The event ledger recorded no nonzero exits or terminal event. The monitor at 10:41:26 independently reported the same counts. Twenty-two active outputs had checkpoints; direct progress was min/median/max 52/2,063.5/16,801. V100 use was 30,312/32,768 MiB, leaving 2,189 MiB free (25% utilization), below the 2,600 MiB admission threshold.

### Seed expansion progress check (2026-11-28 10:44 IST)

At 10:44:16 IST, 28 jobs had exited successfully, 28 were active, and 279 were queued. No failed exits or terminal event were recorded. Checkpoints covered 22 active outputs; progress was min/median/max 156/2,154.5/16,866. V100 use was 30,312/32,768 MiB, leaving 2,189 MiB free (8% utilization), below the 2,600 MiB admission threshold. The 10:41 monitor snapshot was the latest periodic record; the direct status sample confirms continued progress since it.

### Seed expansion progress check (2026-11-28 10:46 IST)

At 10:46:33 IST, 28 jobs had exited successfully, 28 remained active, and 279 were queued. All 28 finish events were return code 0; there was no terminal event. Twenty-three active outputs had checkpoints; progress was min/median/max 234/2,247/16,944. V100 use was 30,312/32,768 MiB, leaving 2,189 MiB free (16% utilization), below the admission threshold. The cohort continued to advance without a new completion in this interval.

### Seed expansion progress check (2026-11-28 10:49 IST)

At 10:49:09 IST, the dispatcher remained live with 28 successful exits, 28 active jobs, and 279 queued. All finish events were zero-exit; no terminal event was present. Checkpoints covered 24 active outputs; progress was min/median/max 338/2,349/17,026. V100 use was 30,312/32,768 MiB with 2,189 MiB free (13% utilization), below the 2,600 MiB admission threshold.

### Seed expansion monitor confirmation (2026-11-28 10:51 IST)

The direct status at 10:51:25 IST and periodic monitor at 10:51:35 agreed on 28 successful exits, 28 active jobs, and 279 queued, with no failures or terminal event. Checkpoints covered 25 active outputs; direct progress was min/median/max 429/2,433.5/17,091. V100 use was 30,360/32,768 MiB with 2,141 MiB free, below the 2,600 MiB admission threshold.

### Seed expansion progress check (2026-11-28 10:53 IST)

At 10:53:50 IST, 28 jobs had exited successfully, 28 were active, and 279 remained queued. All finish events were successful; no terminal event was present. Checkpoints covered 25 active jobs; progress was min/median/max 516/2,531/17,168. V100 use was 30,384/32,768 MiB with 2,117 MiB free (17% utilization), below the 2,600 MiB threshold. The checkpoint state confirms ongoing training; no retry was indicated.

### Seed expansion progress check (2026-11-28 10:56 IST)

At 10:56:04 IST, the dispatcher remained live with 28 successful exits, 28 active jobs, and 279 queued. All finish events were zero-exit; no terminal event was present. Checkpoints covered 25 active outputs; progress was min/median/max 607/2,615.5/17,245. V100 use was 30,384/32,768 MiB, leaving 2,117 MiB free (35% utilization), below the admission threshold. No new completion or failure occurred during the interval.

### Seed expansion monitor confirmation (2026-11-28 11:01 IST)

The direct status at 11:01:02 IST and monitor at 11:01:45 agreed on 28 successful exits, 28 active jobs, and 279 queued. No failures or terminal event were present. Checkpoints covered 25 active outputs; the monitor's progress was min/median/max 828/2,836/17,427. V100 use was 30,384/32,768 MiB, leaving 2,117 MiB free (56% utilization), below the 2,600 MiB threshold.

### Seed expansion progress check (2026-11-28 11:04 IST)

At 11:04:13 IST, 28 jobs had exited successfully, 28 remained active, and 279 were queued. No failed exits or terminal event were present. Checkpoints covered 27 active outputs; progress was min/median/max 919/2,933.5/17,514. V100 use was 30,384/32,768 MiB with 2,117 MiB free (6% utilization), below the admission threshold. The direct poll confirms continued checkpoint progress since the 11:01 monitor sample.

### Seed expansion monitor confirmation (2026-11-28 11:12 IST)

The direct status at 11:12:00 IST and monitor at 11:11:55 reported 28 successful exits, 28 active jobs, and 279 queued. All active outputs had checkpoints; there were no failures or terminal event. Direct progress was min/median/max 1,221/3,234/17,813. V100 use was 30,384/32,768 MiB with 2,117 MiB free (12% utilization), below the 2,600 MiB admission threshold.

### Seed expansion progress check (2026-11-28 11:15 IST)

At 11:15:42 IST, the dispatcher remained live with 28 successful exits, 28 active jobs, and 279 queued. All active jobs had checkpoints; progress was min/median/max 1,364/3,375/17,956. The event ledger still showed no failures or terminal event. V100 use was 30,384/32,768 MiB, leaving 2,117 MiB free, below the admission threshold.

### Seed expansion monitor confirmation (2026-11-28 11:22 IST)

Direct status at 11:22:07 IST and the monitor at 11:22:05 agreed on 28 successful exits, 28 active jobs, and 279 queued. All active outputs had checkpoints, and no failures or terminal event were present. Monitor progress was min/median/max 1,607/3,615.5/18,195. V100 use was 30,384/32,768 MiB with 2,117 MiB free, below the 2,600 MiB admission threshold.

### Seed expansion progress check (2026-11-28T11:34:47+0530)

Direct status and the independent 600-second monitor at 2026-11-28T11:32:18+0530 agree: 28 successful exits, 28 active jobs, 279 unlaunched, and zero failures. All active jobs have checkpoints. Direct progress min/median/max: 2104/4096.0/18685; monitor progress min/median/max: 2000/4005.0/18581. V100: 30384/32768 MiB used, 2117 MiB free, below the 2,600 MiB admission threshold. No terminal event; campaign remains in progress.

### Seed expansion progress check (2026-11-28T11:43:40+0530)

Direct status and the independent 600-second monitor at 2026-11-28T11:42:32+0530 agree: 28 successful exits, 28 active jobs, 279 unlaunched, and zero failures. All active jobs have checkpoints. Direct progress min/median/max: 2455/4427.0/19013; monitor progress min/median/max: 2416/4381.5/18984. V100: 30384/32768 MiB used, 2117 MiB free, below the 2,600 MiB admission threshold. No terminal event; campaign remains in progress.

### Campaign taxonomy and remote publication check (2026-11-28)

The proposal's Track B algorithmic campaign is not running: the registered B128 calibration gate remains failed at seed 9707/update 17, so the proposal primary VG-BGD comparisons remain gated. The active 335-run cohort is a supplementary original-BGD Track A seed expansion. A separate earlier B512 v5 analysis exists at results/bc_fresh_b512_original_sum_v5_stable_mean/analysis/: its verdict records 12/12 validated primary runs and NOT_ESTABLISHED (one realization; no statistical superiority claim). It is exploratory B512 evidence and does not pass or replace the proposal B128 gate. The B512 result files are not tracked in the current server Git tree. At this check, main is at 4979599, four commits ahead of cached origin/main (6779b37); a read-only git ls-remote origin refs/heads/main failed with GitHub Permission denied (publickey). Therefore publication of those results to GitHub is unverified; no push was attempted. Searches of the recovered proposal, master directive, traceability/status documents, and artifact filenames found no separate Track C campaign.

### Seed expansion progress check (2026-11-28T11:53:38+0530)

Direct status and the independent 600-second monitor at 2026-11-28T11:52:43+0530 agree: 28 successful exits, 28 active jobs, 279 unlaunched, and zero failures. All active jobs have checkpoints. Direct progress min/median/max: 2841/4803.5/19403; monitor progress min/median/max: 2802/4769.5/19364. V100: 30384/32768 MiB used, 2117 MiB free, below the 2,600 MiB admission threshold. No terminal event; campaign remains in progress.

### Seed expansion failure diagnosis and progress (2026-11-28T12:17:32+0530)

Direct status at 2026-11-28T12:17:32+0530 and independent monitor at 2026-11-28T12:13:00+0530 agree on 30 successful exits, one scientific numerical failure, 28 active jobs, and 276 unlaunched; the monitor snapshot preceded the direct snapshot and reported 3,193 MiB free, while direct status later reported 2165 MiB free after worker initialization. Active checkpoints: 25; initializing workers without checkpoints: 3.

Failure evidence: planned job index 52, seed 9713, condition f1f83fb9a8d3 (strong severity, 8 switches) stopped at update 4,010 with FloatingPointError: Non-finite predictive surprise. Its last finite prequential record is step 4,009 (NLL 21.3963, accuracy 0.1172); the preserved step-4,000 checkpoint is readable and finite. The same frozen condition seeds 9711 and 9712 advanced past step 4,000 with NLL 0.2311 and 0.2115; seeds 9714 and 9715 were still progressing when checked. This is a seed-specific numerical failure after a domain transition, not a VRAM/OOM or corrupt-checkpoint failure. No algorithm or campaign setting was changed. The original failed artifacts remain preserved. An isolated exact-configuration retry is pending a safe admission opportunity; no retry is launched concurrently against the live queue.

Current direct progress min/median/max: 156/5357.5/11390. V100: 30336/32768 MiB used, 2165 MiB free, below the 2,600 MiB admission threshold.

### Seed expansion progress and retry admission (2026-11-28T12:24:11+0530)

Direct status and independent monitor at 2026-11-28T12:23:12+0530 agree: 30 successful exits, one scientific numerical failure, 28 active, and 276 unlaunched. Direct active checkpoints: 25; active without checkpoint: 3. Monitor GPU sample was 2165 MiB free; direct sample was 2141 MiB free. Both are below the 2,600 MiB admission threshold.

The isolated exact-configuration retry plan for seed 9713 is prepared with a separate attempt output path and unchanged scientific configuration, but has not been admitted. The original 335-job scheduler continues to run its unique planned queue at current VRAM capacity; the failed attempt and checkpoint remain intact. Current direct progress min/median/max: 403/5620.0/11646.


### Track A live continuation snapshot (2026-11-28 12:59 Asia/Kolkata)

The original frozen 360-slot roster has terminal outcomes, not 360 successful runs: the validated analysis classifies 249 records as validated, 42 as latest-attempt execution failures, 25 as resource failures, and 44 as scientific numerical failures. The separate frozen 335-job paired-seed expansion remains active. At 12:59, 59/335 had launched, 31 had finished (30 successful exits and one scientific numerical failure), 28 were active, and 276 remained queued. All active workers had checkpoints; last-step range was 1,776–12,956 with median 7,005. The V100 had 30,384 MiB used and 2,117 MiB free. The VRAM-only process inventory showed 28 Track A workers at 1,028 MiB each plus one other process at 1,588 MiB. The dispatcher admission threshold is 2,600 MiB free, so no additional run fit at this snapshot. The dispatcher, 10-minute progress monitor, and completion watcher were alive. No GPU-utilization telemetry was queried or used.

Index 52 (seed 9713, condition `f1f83fb9a8d3`) ended with the already documented non-finite predictive-surprise scientific failure. Its exact-configuration reproducibility attempt remains prepared under a separate output path and has not been launched; preserve both outcomes and do not bypass VRAM admission. The fail-closed expansion analyzer remains gated on a clean terminal event for all 335 planned indices. The B128 detector calibration gate remains failed, so no proposal primary VG-BGD comparison or optional H4 campaign is authorized by current evidence.

### Early validation of completed expansion runs (2026-11-28 13:12 Asia/Kolkata)

An independent read-only `validate_run()` pass checked all 30 zero-exit expansion outputs completed at validation start. All 30 passed, including current source fingerprint, completed traces, and final checkpoint attestation. Receipt: `results/research_recovery/track_a_seed_expansion_early_validation_20261128.json` (SHA-256 `6ea17618cbfc1b0410e85e232cd39a3d459fc13074481ea98987cfd53094ae75`). This is an early subset audit only; the final analyzer will revalidate every successful output after all 335 plan indices terminate.

### Track A scheduled progress sample (2026-11-28 13:14 Asia/Kolkata)

The 10-minute monitor recorded 59/335 launched, 31 finished (30 successful exits and one scientific numerical failure), 28 active, and 276 unlaunched. Every active worker had a checkpoint and progressed since the prior 12:59 snapshot: minimum last step rose 1,776→2,364, median 7,005→7,607, and maximum 12,956→13,555. V100 memory remained 30,384 MiB used / 2,117 MiB free, below the frozen 2,600 MiB admission threshold; the single dispatcher and both persistence/monitoring processes were alive. The frozen plan and scheduler event log are unchanged.

### Frozen expansion inputs independently reverified (2026-11-28 13:16 Asia/Kolkata)

The 335-job plan, preflight, data receipt, schedule receipt, scheduler manifest, scheduler source, and analysis source all match their recorded SHA-256 values. Scheduler-to-receipt cross-links, the 335-job preflight count, and uniqueness of all 335 job IDs also pass. Audit: `results/research_recovery/track_a_seed_expansion_frozen_input_audit_20261128.json` (SHA-256 `ab15f7cdb778b02aea2854b694f45c26e8166edc3308e21680f5a84ae6e878fb`). The active append-only event log must be hashed again after terminal state.

### Original 360-slot roster integrity recheck (2026-11-28 13:18 Asia/Kolkata)

The expansion analyzer prior-v6 verifier rechecked all recorded input/output and analyzer hashes and confirmed 360 run rows across 67 conditions. Counts remain 249 validated, 42 execution failures, 25 resource failures, and 44 scientific failures; every row marked validated carries full-run validation and current-source evidence. This confirms terminal outcome coverage, not 360 successful runs. Receipt: results/research_recovery/track_a_360_v6_integrity_audit_20261128.json (SHA-256 39f5bd1d92db0b15d8ab0cd6797ade5fdfdff0c18f06c5c2763189b4f90846f2).

### Exact seed-9713 retry prelaunch audit (2026-11-28 13:22:34 +0530)

The isolated retry plan SHA-256 matches its frozen retry manifest; the retry has the same seed and scientific configuration as failed index 52, changing only the output directory. Its output path is absent, so no duplicate attempt is running. It remains prepared until it can fit safely after the unique frozen 335-job queue is exhausted. Audit: results/research_recovery/track_a_seed_expansion_retry_job_0052_prelaunch_audit_20261128.json (SHA-256 7441bc6c41a1932818cd1aaaca341c4fa80f045cca5a7ab6284560ed2a97bb0e).

### User-requested fleet shutdown (2026-11-28 13:36:18 +0530)

All Drift-Aware-BGD training workers, dispatcher, completion watcher, and progress monitor on Mtech were stopped. The 28 in-flight expansion attempts had been launched but had no scheduler finish event; their output folders, logs, and existing checkpoints are preserved and listed with last trace step in results/research_recovery/track_a_campaign_halt_20261128.json. Thirty runs remain successful, index 52 remains a recorded scientific failure, 276 plan jobs were unlaunched, and the 28 active attempts are now interrupted. V100, L40, H100, B550, and Kakarot had no matching repo run processes at the fleet check; their unrelated jobs were left untouched. Mtech V100 use fell to 1,592 MiB. The frozen scheduler event log was left unchanged; campaign manifest status is halted_by_user.
