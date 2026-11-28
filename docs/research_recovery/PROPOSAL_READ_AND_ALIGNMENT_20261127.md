# November 5 proposal: read-through and execution alignment

**Source:** `docs/research_recovery/Anurag_Basistha_Proposal_20261127.pdf` (14 pages, 300,113 bytes, SHA-256 `3f7a62fa6860515efa84c329dc383e3eeec07811e06d7eacf9119bda8ce78805`). The PDF was copied byte-for-byte from the user-specified Kakarot path to MtechDEServer1. Full extracted page text is preserved in `results/research_recovery/proposal_fulltext_20261127.txt`.

This is a prospective protocol, not an empirical report. Its cover and page 14 explicitly say that no experiments or performance claims are presented and prohibit claiming VG-BGD prevents catastrophic forgetting without matched evidence.

## Proposal objective and constraints

The central question is whether a task-free Bayesian learner can infer actionable changes in drift rate, magnitude, and persistence from causal evidence, then alter parameter uncertainty to improve new-domain learning while preserving prior knowledge. The baseline is the original online diagonal-Gaussian BGD update. VG-BGD is a candidate hypothesis, not an established method.

The four research questions ask how rate, size, dwell, and recurrence affect BGD; whether causal signals detect persistent change at a tolerable false-alarm rate; whether gated diffusion improves the adaptation-retention frontier over both original BGD and matched constant diffusion; and whether any benefit generalizes across benchmarks, seeds, permutations, evaluation rules, and compute budgets.

The falsifiable hypotheses are: H1, BGD's adaptation and retention vary with transition duration at fixed endpoints and expected exposure, with no assumed direction; H2, calibrated surprise plus lagged posterior/gradient diagnostics detects persistent change better than surprise alone at matched false-alarm rates; H3, bounded volatility-gated selective diffusion improves the frontier over original BGD and equal-average diffusion; H4, persistence-sensitive gating causes less historical damage from brief anomalies than immediate spike response.

### Learner/evaluator separation

The learner receives inputs before prediction, then contemporaneous supervised labels. It must not receive hidden domain identity, task index, boundaries, mixture weight, transition length, future observations, or held-out evaluation labels. Use one global ten-class output and one task-unconditioned classifier. The evaluator alone records source, schedule, seeds, and held-out per-domain tests. Hidden-state poisoning tests are required.

### Controlled primary stream

The proposal specifies five permuted domains, 20,000 scheduled minibatch calls, batch size 128, target exposure 4,000 batch-equivalents per domain, and the planning convention K=10 Monte Carlo gradient samples. For the exposure-balanced symmetric ramp, R in {0, 50, 200, 800, 3200}; holds are set so each domain receives equal expected exposure. Realized source counts and imbalance must be logged. A separate fixed-H study intentionally changes total exposure and must not be conflated with the balanced causal study. Linear, cosine, and steep-power ramps distinguish transition shape; abrupt change is R=0.

### VG-BGD causal policy

Surprise is computed from pre-update predictions and current observed labels. Posterior KL and gradient conflict are lagged completed-update diagnostics. Standardization, nonnegative score weights, robust scale floors, thresholds, and persistence are selected only on independent training-derived streams. A one-sided cumulative statistic produces bounded volatility. Nonnegative diagonal process noise is applied before the unchanged BGD likelihood update; it is capped and selective by historical posterior variance, with a possible small plasticity floor. No Q, detector, sampler, or threshold modification can be treated as a calibration pass without its prespecified gate.

### Comparators and ablations

M1 original BGD; M2 passive detector-only; M3 constant diffusion matched in average added variance; M4 surprise-only immediate global diffusion; M5 persistent multi-timescale global-gated diffusion; M6 full selective VG-BGD; M7 ablations of gradient-conflict, posterior-KL, uncertainty gate, and g_min; M8 FOO-VB and Li et al.'s irregular-shift Bayesian method where protocol comparability is genuine. Fast/slow posterior is secondary exploratory work. Match hyperparameter budget and training-derived validation access.

### Work packages and evaluation gates

1. Reproduce official BGD, continuous stream, predictions, optimizer tests, frozen baseline, smoke run.
2. Build hidden-state-safe balanced streams, exact exposure audit, stationary negative controls, separation tests.
3. Measure original-BGD rate/magnitude curves and posterior diagnostics with seed-level failures recorded.
4. Calibrate detector false alarms and latency against passive baselines.
5. Test VG-BGD and ablations with method-parity tests, compute accounting, sensitivity analysis.
6. Validate across at least five independent scientific seeds, paired outcomes and intervals; increase seeds if uncertainty is uninformative. Report paired seed-level results, 95% intervals and robust paired bootstrap. For rate sensitivity, use a prespecified mixed/hierarchical model, not minibatches as independent samples. Control or label multiplicity.

Primary endpoints are complete-stream prequential NLL and historical-retention AUC. Secondary outcomes include accuracy, final forgetting, detection latency/recall, false alarms per 1,000 minibatches, rate fidelity, recurrence recovery, calibration, and efficiency. Success requires a statistically and practically meaningful frontier improvement over both original BGD and matched constant diffusion, with acceptable false alarms and compute. A faster adaptation that loses substantially more old-domain accuracy is a trade-off, not success.

The planned grid is computationally heavy (20,000 calls × K=10 per run). Run a measured engineering pilot first; report GPU, throughput, CUDA, VRAM, utilization, CPU/data-loader bottlenecks, evaluation/checkpoint/detector overhead. Do not infer runtime from FLOPs. Publish failures, exclusions, and interruptions.

## Alignment with MtechDEServer1 evidence

| Proposal requirement | Current evidence | Status |
|---|---|---|
| Original BGD source/update reproduction and invariants | Prior source audit, parity tests, and source-first checks are documented in the server directive/traceability. | Code-level evidence exists; it is not a completed proposal campaign. |
| Proposal B=128 stationary calibration before expensive comparisons | Registered calibration reproducibly fails numerically at seed 9707, step 17, with no detector/Q active. Queue-order diagnostics identify the failing stream trigger but no protocol-preserving repair has passed the unchanged gate. | **Blocked at the required gate.** Keep it failed. |
| Original-BGD rate, recurrence, transient characterization | Frozen 360-attempt Track A roster is terminal. Correct analyzer v4: 249 valid outputs, 42 latest-attempt execution failures, 25 resource failures, 44 scientific failures. All 67 conditions have incomplete five-seed coverage; 0 zero-valid conditions. This is original-BGD characterization and descriptive only. | **Executed with incomplete coverage and many failures; not VG-BGD evidence.** |
| Proposal B128 factorial and comparisons | No valid 300-job original-BGD/constant-Q/VG-BGD primary comparison exists. The calibration gate failed before launch. | **Not executed; must not launch by bypassing gate.** |
| Detector training/independent calibration, matched false-alarm analysis | Prior detector work and B512 traces exist but do not clear the B128 gate or establish full five-seed detector performance. | **Incomplete/inconclusive.** |
| H4 transient/recurrence follow-up | Track A includes descriptive original-BGD pulse/return cases. No gated VG-BGD versus immediate-spike comparison is valid. Proposal's H4 tests differential historical damage under matched methods. | **Proposal H4 comparison not executed; do not run until core gates justify it.** |
| Five-seed statistical validation and multiplicity | Existing five seeds are development/descriptive and exact sign-flip resolution for 5 paired seeds cannot reach two-sided p<.05; multiplicity constraints are documented separately. | **Design reconciliation needed before confirmatory claims.** |
| Compute budget and reproducibility artifacts | Track A manifests, logs, run validation, scheduler/event records, retained failure archive, and analysis manifests are present. Some historical runs lack replayable checkpoints. | **Partial; state/semantics limits remain explicit.** |
| Prior art / novelty | Focused primary-source evidence matrix includes BGD, FOO-VB, Li et al. and adjacent methods; direct comparable experiments are absent and novelty is unresolved. | **Partial literature review; no novelty or superiority claim.** |

### Correct Track A interpretation

The frozen continuation had 215 valid successes and 55 failed attempts among its 270 jobs. The other 90 original outputs comprise 34 validated completions and 56 failures. Therefore the full 360 output records are **249 validated completions and 111 failures**, classified by the latest attempt as 42 execution, 25 resource, and 44 scientific failures. The 42 checkpointless retries reproduced one seed-9707 numerical trajectory after 16 saved rows, but those diagnostics are separate from the 360 records. Of 25 resource retries, 14 validated, 9 failed numerically at seed 9707, and 2 had invalid posterior failures. A stale `failure.json` in a checkpointless interrupted directory is historical; the latest scheduler classification is execution failure.

The data support descriptive original-BGD analyses only. No confirmatory p-values are computed, no condition has five valid seeds, and failed attempts are not independent scientific replicates. This does not answer H1 across independent seeds, validate H2's independent calibration, establish H3, or test H4's differential damage claim.

## Decision and next work

Preserve the failed official calibration status and all original outputs. The next scientific step is a protocol-preserving fix only if source and tests show it leaves the registered sampler, loss, initialization, and BGD update semantics intact; then rerun the unchanged calibration gates. If no such repair is established, document the baseline stability failure as a result and do not proceed to VG-BGD claims. Independently, finish versioned descriptive Track A and event analyses, provenance hashes, and the requirement ledger. The proposal's conditional H4 work remains deferred unless future valid core comparisons justify it.

## Final provenance-controlled outputs

Analyzer v5 reads the immutable snapshot `results/research_recovery/track_a_analysis_input_ledger_20261127_v1.json`; its report manifest and the event-analysis v6 manifest both verify against files currently on Mtech. The corrected 360-record status totals are 249 validated, 42 execution failures, 25 resource failures, and 44 scientific failures. All 67 conditions remain short of five validated seeds. This remains descriptive source-original BGD work; no VG-BGD comparative result or confirmatory p-value is present. Event analysis v6 has 75 recurrence events, including 30 returning-domain events; mean change over the return window is 0.0333 and median is 0.0185. Among 67 pulse records, median maximum transient damage is 0.002 (mean 0.00304; range 0 to 0.038); all were at the reference before return, so post-return latency is unavailable. These summaries do not test the proposal H4 comparison.
