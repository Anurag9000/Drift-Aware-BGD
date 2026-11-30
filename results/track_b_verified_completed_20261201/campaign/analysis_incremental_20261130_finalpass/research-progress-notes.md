# Track B research analysis — interim notes

Status captured 2026-11-30 04:42 UTC. This is an incremental analysis, not the final campaign verdict. Source ledger: 309 logical jobs. Snapshot: 280 `VERIFIED_COMPLETE`, 6 `RUNNING`, 8 `SCIENTIFIC_FAILURE`, 15 `BLOCKED_GATE`. The 04:38:52 UTC fleet poll reconciled 361 attempts across the four execution hosts with no poll errors. All five authorized remote GPUs remain represented in the fleet configuration. No pending eligible job was present.

## Inputs and reproducibility

Primary machine-readable analysis: `aggregate.json` (280 verified records; 0 collection errors; descriptive inference only). Seed-level table: `seed_level.csv`. Auxiliary outputs: `auxiliary/A01-exact-bayes.json` through the currently generated work packages. All quantitative statements below are computed from those artifacts; the package remains in progress.

## A01 — exact/static Bayesian and numerical toy references

Status: `EVALUATED`. Scope explicitly says static exact Bayesian reference, not an optimal dynamic filter.

- In the binary conditional-conflict toy, separately optimal risk is 0.1, while joint risk is 0.5; the frozen-A rule has risk 0.9 on B and the measured incompatibility is 0.4. Covariate and label-prior toys have joint risk 0.1, matching separate risk. These are analytical toy distributions, not neural-network evidence.
- With one to sixteen unique observations repeated to 64 presentations, the repeated-data experiment illustrates that treating duplicate noisy presentations as independent can make posterior variance too small. The artifact itself warns that repeated copies of one noisy observation are not independent evidence.
- In the fixed quadratic simulations, MC estimators recorded negative curvature-direction estimates; antithetic sampling reduced their occurrence for the shown seed. Posterior-scale changes are small in the shown trajectories. This supports only the implemented quadratic cases, not a global neural-network stability claim.

## A02 — passive detector audit

Status: `EVALUATED`. Thresholds were fitted/audited in separate roles. The interpretation field explicitly says the common false-alarm ceiling does not make realized operating points equal and the synthetic rate proxy is not population total variation.

For the full detector, the two stationary audit runs each have one false alarm in 19,800 eligible batches (0.0505 per 1,000); mean active fraction is 3.77% and the stationary gate passes. Across five independent drift runs per rate:

| Synthetic transition rate | Recall | Mean delay (updates) | False alarms per 1,000 | Precision | Mean rate-proxy Spearman |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 0 | 0.07 | 0.754 | 0.452 |
| 200 | 1.00 | 49.95 | 0.07 | 0.747 | 0.097 |
| 3,200 | 1.00 | 808.2 | 2.52 | 0.077 | 0.025 |

The surprise+KL policy has an independently calibrated stationary false-alarm rate of 0.101 per 1,000 and 4.75% active fraction. At rate 3,200 it has 1.00 recall, mean delay 829.4 updates, 0.15 false alarms per 1,000 and 0.602 precision. These are not a matched realized operating point, so they do not establish detector superiority. Surprise-only CUSUM is `INCONCLUSIVE` because no candidate met its alarm/occupancy budgets. Immediate-only policies miss gradual rates 200 and 3,200 in this audit. Treat all these as finite-cohort descriptions, not population guarantees.

## A03 — evaluator-only checkpoint probes

The initial output is `auxiliary/A03-checkpoint-probes.json` with status `PARTIAL`. Three fixed historical B01 probes were rejected by the worker’s authorized-results-root guard; the probe itself did not execute in those attempts. The same worker is now being invoked with each exact, ledger-verified historical run directory as the sole additional state root; the guard remains active. B01-000, B01-005 and B01-010 have all completed (30 predictive rows and 120 perturbation records each). Their config digests, checkpoint records, dataset fingerprints and validation split match the cached independently audited run records. The reconciled A03 output remains `PARTIAL`: two B05 candidates are unavailable because their runs are blocked by the stationary-competence gate; that gate is not being bypassed. The original failure output and per-probe repair files are preserved.

A03 uses only fixed validation examples (at most 256 per domain) and makes no training updates. Individual checkpoint probes are descriptive and are not independent seed-level replications. Across the eight selected checkpoints, the median within-parameter/perturbation-scale Spearman correlation between posterior-variance quintile and absolute historical-loss change was negative in every checkpoint (medians ranged from -0.60 to -0.95); some individual parameter/scale groups were positive. This is suggestive only: each quintile has two random-sign trials, checkpoint selection is fixed rather than outcome-based, and the two gated B05 probes are missing. Matched-norm gradient interventions also varied by condition: all eight scaled-direction steps reduced the measured historical loss in these validation probes, while two of eight raw-gradient steps increased it; this is an evaluator-only, small fixed cohort and does not establish a general importance rule.

## A04 — recurrence, transient and corruption controls

Status: `EVALUATED`. Scope limits return-versus-fresh comparisons to exact compatible controls and matched elapsed updates, not matched exposure; it disclaims universal or unpaired savings claims.

- The package covers 86 B01 runs and 341 transition events (102 returning-domain events, 239 non-return transitions). Multi-excursion recovery is not applicable for all 86 under the non-custom visit stream; transient recovery is not applicable for 68 non-pulse runs and computed for 18 pulse runs.
- Ten corruption-versus-clean pairs realize 27,458 corrupted labels. Most paired mean accuracy differences are near zero; the two seed-9714 variants show lower mean accuracy by about 0.005. No inferential claim is made from these repeated within-stream measurements.
- Six return-versus-fresh events provide 40 matched samples; return accuracy exceeds the fresh reference at all 40 samples (mean difference 0.038, median 0.0205). These observations are clustered within only six events and are descriptive, not 40 independent replicates.

## A05–A08 and remaining work

- A05’s original all-dependencies result is preserved as `BLOCKED`; an additional tested partial analysis uses only the four independently verified target domains. Targets are 0.873, 0.8712, 0.8775 and 0.8748 for domains 0–3. The 22 compatible B01 configurations are all from the same environment seed, so they are not 22 independent replications. Across them, target-domain 1/2/3 events are adapted in 22/22, 19/19 and 16/16 observed events (median 449 updates each); all six observed domain-0 events are right-censored. Sixteen domain-4 target events are marked missing, not imputed, because B16 seed 10505 failed scientifically. The partial analysis is explicitly `PARTIAL`, and the original blocker remains.
- A06 aggregate is evaluated over the 280 verified records; incomplete jobs remain visible in `aggregate.json` and are not imputed.
- A07 is an analytical extension only and explicitly does not claim a neural offline joint model.
- A08 historical inference is running on the H100 host as a CPU evaluation. It uses the official test split only for the registered evaluator comparison; no training or test-based tuning is performed. A09/A10 and the completion receipt remain pending.

## Campaign interpretation limits

The 15 B05 gates remain blocked because the preregistered stationary CIFAR competence mean was below 0.50 (observed mean 0.4616); changing thresholds or relaunching those configurations would alter the gate. Eight jobs are scientific failures, not infrastructure retries. Six training jobs remain live. Do not report this interim analysis as campaign completion or as evidence that every hypothesis is supported.

## 05:12 UTC evidence update — campaign and failure audit

A scheduled four-host poll completed at 05:08:52 UTC with no host errors. The authoritative state still contains 309 logical jobs: 280 `VERIFIED_COMPLETE`, 6 `RUNNING`, 8 `SCIENTIFIC_FAILURE`, and 15 `BLOCKED_GATE`; there are no `READY` or pending jobs. The six live jobs remain on the L40. The 15 B05 runs remain gated by the preregistered stationary CIFAR competence threshold; do not launch them without satisfying that gate.

All five authorized GPU UUIDs were queried for VRAM only (no GPU utilization). Free memory at 05:09 UTC was Mtech V100 19,521 MiB; V100-server 3,602 MiB; L40 18,393 MiB; H100 GPU 0 58,932 MiB; H100 GPU 1 56,776 MiB. Aggregate free VRAM was 157,224 MiB (153.54 GiB). All four remote hosts also reported more than the configured 20,480 MiB free-disk and 2,048 MiB available-RAM minimums. Available memory was taken from the host `available` field. Free VRAM does not create eligible work; do not duplicate jobs or bypass gates.

A new failure inventory, `failure-inventory-verified-20261130T0512Z.json`, records the state-file SHA-256, all 8 scientific failures, their 21 attempt records, per-attempt hashes for state/launch/request/config/manifests/failure traces/logs, dataset fingerprints, package fingerprint, normalized scientific-configuration hashes (excluding only attempt-specific output paths), finite pre-failure trace checks, exit codes and OOM-signature checks. All 21 attempts have their required artifacts; every failure is an explicit `FloatingPointError` with a reconciled finite prefix, nonzero terminal code, and no OOM signature. Per logical job, normalized scientific configuration, dataset fingerprints and package fingerprint match across retries. This supports the classification as observed numerical failures under the registered configurations; it does not claim that the instability mechanism has been repaired.

The retained traces show deteriorating finite values before failure: B10-mc2’s last finite posterior KL is about 4.70e42 at step 6; B11-mean-only’s last finite update norm is about 3.11e19 at step 8068 before the repeated step-8069 failure. B01-120 diverged at steps 16, 1011 and 16 across H100/Mtech/L40; B01-130 at 16, 1011 and 16; B03 at 13, 14 and 14; B16 at 12, 12 and 13 (the last reports an invalid posterior). These failures are preserved as outcomes; no scientific hyperparameters or safeguards were changed to turn them into successes.

A08 remains active through the same previously confirmed SSH child process (PID 3367614 under analysis PID 3342701); at 05:10:56 UTC its elapsed time was 44:22 and no output artifact had appeared. It is the CPU historical-inference worker on the H100 host, not a GPU training attempt. Continue it; quiet output alone is not evidence of a stall. Next full passive fleet poll is due 05:18:52 UTC.

## A09 status correction — 05:14 UTC

The previous A09 label `EVALUATED` was too strong: the runner treated existence of `profile_receipts.json` as sufficient. I added a coverage validator and regression test. For the registered five GPUs and seven profiles per device, the validator finds 33/35 measurements, with two explicit H100 GPU 0 blocks (`neural_vbs`, `paper_mlp`) due to an existing live or unaudited attempt. The corrected A09 verdict is `PARTIAL`, with no invalid receipt identities. The measured profile peaks are retained in the receipt records; no profile was launched on an occupied GPU.

The targeted regression and full `tests/test_track_b_fleet.py` passed (22 tests, 3.93 seconds); `git diff --check` and `compileall` also passed. Test logs and a hash receipt are under `verification/a09_profile_coverage/`. The live auxiliary runner had already imported the earlier code, so its later A09 output must be reconciled with `A09-profile-coverage-audit.json` before creating the final completion receipt.

## 05:19 UTC fleet poll and A08 health check

The 05:18:52 UTC fleet poll reconciled all 361 attempts across four hosts with no errors; logical-job counts remain 280 verified, 6 running, 8 scientific failures and 15 gate-blocked. Five-GPU free VRAM was Mtech 22,039 MiB, V100-server 5,282 MiB, L40 18,393 MiB, H100 GPU 0 58,926 MiB and H100 GPU 1 56,882 MiB (161,522 MiB / 157.74 GiB total). Host RAM and disk headroom remain above configured minimums. No unique ready job exists, so dispatch remains idle by design.

At 05:22 UTC the same A08 remote worker PID 3206135 was `Rsl`, with 56:34 elapsed, 1:43:35 accumulated CPU time, about 1.2 GiB RSS and 183% CPU. No result file had been written yet. This is active CPU work, not a stalled/finished attempt; continue it and reassess at the next due poll. The inference uses the pinned five original-author rules and official MNIST test split, with no training or tuning.

## 05:29 UTC fleet poll and A08 health check

The scheduled fleet poll reconciled 361 attempts across all four remote hosts with no errors. Counts remain 280 verified, 6 running, 8 scientific failures, 15 gate-blocked, and zero ready/pending/retry-ready. Five GPUs reported 163,814 MiB (159.97 GiB) free: Mtech 24,359 MiB, V100-server 5,296 MiB, L40 18,393 MiB, H100 GPU 0 58,922 MiB and H100 GPU 1 56,844 MiB. Host RAM/disk limits remain above the configured admission minimums. Six Track B processes are visible on the L40; the other listed compute processes are not Track B attempts. I left all unrelated processes untouched. Resource/process details and the state hash are in `fleet-resource-poll-20261130T0529Z.json`.

A08 worker PID 3206135 remains running (`Rsl`), now 1:04:14 elapsed, 1:57:53 accumulated CPU time, 183% CPU, about 1.2 GiB RSS. No inference artifact has appeared; the worker writes it only after finishing. Its substantial CPU-time increase confirms forward progress. Continue monitoring rather than restarting it. Next passive fleet poll is due 05:38:53 UTC.

### 05:36 UTC — numerical-failure causal review

Reviewed archived `failure.json`, configs, pre-failure `prequential.jsonl`, and training logs for all eight `SCIENTIFIC_FAILURE` logical jobs (17 attempts). Added `numerical-failure-causal-review-20261130T0536Z.json` (SHA-256 `3ec8b306b127ecaaa3bc74353a9fcb55114edea73bde4c7a5cdd8bf31942ff41`). It confirms finite trace prefixes, recorded FloatingPointErrors, no OOM evidence, and cross-device exact-configuration consistency where retries exist. For `B11-mean_only-s9711`, two identical same-host failures end at step 8069; update norm grows from 1.11e9 to 1.00e13 to 3.11e19 across steps 8066–8068 while gradient norm also explodes. This is direct evidence of numerical divergence. Other failures have no persisted tensor diagnostics sufficient to name a deeper mechanism; the report explicitly leaves that causal detail unresolved. No source/config/seed was changed and no unchanged retry was launched. Therefore none of the failed jobs is currently eligible for a blind concurrent relaunch; any recovery requires new evidence of an implementation defect and a scientifically faithful, tested correction.

### 05:39 UTC — scheduled fleet reconciliation and resources

The coordinator completed its 600-second passive poll at 05:38:53 UTC and reconciled all four remote hosts with no count changes: 280 `VERIFIED_COMPLETE`, 6 `RUNNING`, 8 `SCIENTIFIC_FAILURE`, 15 `BLOCKED_GATE`, and zero ready/pending/retry-ready. I captured per-GPU memory plus host RAM and `/home` free disk in `fleet-resource-poll-20261130T0539Z.json` (SHA-256 `a65b011f0cb3f5e84bbbd03c2dfee9a92b166d2a4fa8a6e90df08027c370249d`). Five devices had 164,072 MiB (160.23 GiB) free: Mtech V100 24,347 MiB; V100-server 5,584 MiB; IIITD L40 18,379 MiB; H100 GPU0 58,918 MiB; H100 GPU1 56,844 MiB. All hosts exceeded 2,048 MiB available-RAM and 20,480 MiB free-disk minimums. The six Track B PIDs match the six live ledger jobs on the L40; other GPU processes were left untouched. GPU utilization was not queried.

A08 inference remains live on H100 CPU (PID 3206135): elapsed 1:14:30, accumulated CPU 2:16:51, 183% CPU, about 1.2 GiB RSS. Its CPU time increased about 19 minutes since the prior 05:29 check, confirming progress; it has not emitted its terminal artifact yet. Continue without restarting. Next fleet poll due 05:48:53 UTC.

### 05:43 UTC — B05 competence-gate audit

Independently read the five `B05-stationary` verified results from the authoritative fleet state and the preregistered gate from `configs/track_b/jobs.jsonl`. Final-seen accuracies are 0.451, 0.469, 0.435, 0.486 and 0.467 (mean 0.4616). All exceed the 0.40 individual floor; the mean fails the 0.50 prerequisite. The 15 dependent B05 jobs are therefore legitimately blocked by the registered scientific gate, not by missing hosts, memory or dependency results. Saved `B05-competence-gate-audit-20261130T0543Z.json` (SHA-256 `f7edff92c824aeae5933e958d179c7d413ab84f6daf5fc6d06fa13e75647ec90`). No gate threshold was changed.

### 05:44 UTC — full repository software verification

Ran the full test suite in the main_sync checkout at HEAD `b72768745e53179f71639d671082261e07f1cb61`, with CUDA explicitly hidden and pytest installed in a separate verification target so the live analysis environment was not modified. Result: **991 passed, 1 skipped, 17 warnings in 47.33s**. The only skip is `tests/test_cuda_checkpoint_resume.py` because CUDA was intentionally unavailable in this CPU verification process. `python -m compileall -q src tests scripts` also exited 0. The log and environment/provenance receipt are in `verification/full_suite_20261130/`; receipt SHA-256 `0d8dca70e12d1a3f3879d2fcbd9e5606a0fd8eabf8cf748f83c21ff85854641b`, log SHA-256 `c832008280abcaa9f1f835798e4aa0e722634bf0d43ea548c6aa4c68b139a8eb`. This verifies local CPU tests, not CUDA runtime or GitHub Actions.

### 05:49 UTC poll / 05:54 UTC detailed progress capture

The coordinator’s scheduled poll at 05:48:53 UTC reconciled 361 attempts across all four hosts with no errors and no ledger changes (280 verified, 6 running, 8 numerical failures, 15 gate blocks, 0 ready). A detailed resource and trace-progress capture is saved as `fleet-resource-progress-20261130T0554Z.json` (SHA-256 `a24ec18a3a3ebfeae82bcb67589dbd34a8fd7c06bdf8c027f788f42c8524ad35`). Five GPUs showed 162,974 MiB (159.15 GiB) free: Mtech V100 16,109 MiB; V100-server 12,730 MiB; L40 18,379 MiB; H100 GPU0 58,912 MiB; H100 GPU1 56,844 MiB. Host RAM and free disk remain above configured minima. All six running traces were recently written: B03-s2020 reached step 82,624/93,800 (88.1%); the five B08 jobs reached 2,569–2,626/4,000 (64.2–65.6%). Last finite NLL values are included in the artifact. This rules out a silent stall at this observation. No eligible queued work exists, and no unrelated GPU process was touched.

A08 historical inference remains on H100 CPU PID 3206135, elapsed 1:26:39, CPU time 2:39:31, 184% CPU and ~1.2 GiB RSS; CPU time increased since the last check and the process remains live. No terminal inference artifact yet. Next fleet poll is due 05:58:53 UTC.

### 05:55 UTC — independent job-ledger audit

Ran the repository’s read-only `track_b_fleet.py audit` against the frozen Track B ledger. It reports 309 unique logical jobs and `configuration_preflight_passed_not_execution_validation`; block counts reconcile to B01 88, B02 20, B03 3, B04 40, B05 20, B06 10, B07 20, B08 10, B09 10, B10 37, B11 20, B12 10, B13 5, B14 10, B15 1, B16 5. The ledger’s historical categories (12 reusable successes, 13 interrupted, 1 prior scientific failure, 62 unlaunched, 221 new) sum to 309. The audit artifact is `verification/full_suite_20261130/ledger-audit.json`, SHA-256 `9bb54a97da40a03c01be41d1d3079059a49f4ee6e473ca3a1c3cb9c7324b4d1f`; it is configuration preflight evidence, not run completion evidence.

### 06:02 UTC — placement and throughput review

The six L40 training processes remain alive and each uses roughly one CPU core (~94.9–95.8% CPU). Trace deltas confirm ongoing progress: B03 advanced 557 steps in about six minutes; each B08 job advanced 13 steps in about five minutes. This is slow, but there is no silent stall. The L40 host has 32 logical cores and load average ~16.1; alternate hosts are more constrained by CPU load (Mtech 66.7/40 cores, V100 72.6/40, H100 1536.3/64). A transfer therefore has no evidence-backed expected speedup and risks losing progress; no migration was made. Detailed evidence and the explicit migration decision are recorded in `placement-throughput-assessment-20261130T0602Z.json` (SHA-256 `51367251b2f89a58384d57bf4122cc42ca4ded29be2bc3c17c071d1bd53b1395`). GPU utilization was not queried. Queue remains empty of eligible unique jobs. Next fleet poll due 06:08:53 UTC.

### 05:59 UTC — scheduled poll and six-job progress

Coordinator poll `05:58:53.596506Z` reconciled all four hosts with no errors and no count changes: 280 verified, 6 running, 8 scientific failures, 15 gate blocks, zero eligible queue. Fresh detail is saved in `fleet-resource-progress-20261130T0559Z.json` (SHA-256 `8637cad2a57d7e35c51db44986f0d599e3f4f7411a556c212e8b3fcbb8add51e`). At the resource capture, aggregate free VRAM was 166,882 MiB (162.97 GiB): Mtech 19,611 MiB, V100-server 13,140 MiB, L40 18,379 MiB, H100 GPUs 58,908 and 56,844 MiB. All host RAM/disk minimums passed. The L40 training traces advanced; B03 is at 83,181/93,800 and the five B08 jobs are at 2,582–2,639/4,000. Process CPU evidence and host-load comparison support keeping the active jobs on IIITD for now. A08 remains live on H100 CPU. No eligible unique jobs were available to launch.

### 06:09 UTC — scheduled fleet poll and current progress

The coordinator completed its 06:08:53.665542 UTC poll across all four hosts with no reconciliation errors. Counts remain 280 verified, 6 running, 8 scientific failures, 15 gate blocks, and no ready/pending/retry-ready jobs. Resource and progress evidence is saved in `fleet-resource-progress-20261130T0610Z.json` (SHA-256 `19ecf82e5768b700d93e77c1911d481a7b93445a3a0c546581e60d752cc08cee`). Aggregate free VRAM is 165,114 MiB (161.24 GiB); host RAM/disk remain above minimums. B03-s2020 is at 84,246/93,800 (89.8%); five B08 jobs are at 2,613–2,678/4,000 (65.3–67.0%). Their traces have advanced since the prior capture. A08 inference remains live on H100 CPU, PID 3206135, elapsed 1:44:13 and CPU time 3:11:26; no result artifact yet. There are still no eligible unique jobs to dispatch. Next fleet poll due 06:18:53 UTC.


### 09:51 UTC — coordinator recovery and incremental auxiliary resume

The 06:28 fleet reconciliation was interrupted when the coordinator exited during remote inventory. Noninteractive inventory initially failed on IIITD/H100 because SSH password auth was required; the credentials already authorized in the local machine inventory were used to establish persistent SSH control masters, and the coordinator was restarted only after all four host inventories were reconciled. The recovered ledger poll at 09:42:15 UTC had no errors and updated B03-s2020 to VERIFIED_COMPLETE: 281 verified, 5 running, 8 scientific failures, 15 B05 gate blocks, no eligible jobs. The five running jobs are the remaining B08 matrix runs on the L40.

The local auxiliary runner had exited without an A08 receipt. At 09:47 UTC the H100 `paper-inference` worker PID 3206135 was still alive (CPU-bound; about 213% CPU) and writing its result on H100, so it was not relaunched. Its terminal result is still pending. The local log contains only a NumPy overflow warning and no traceback or completion record; the local runner exit cause is unresolved.

To resume independent work without repeating A08, `scripts/run_track_b_auxiliary.py` now supports `--only`, dependency-scoped collection, lazy disk-backed receipt loading, and streaming atomic cache writes. A09 and A10 were run selectively: A09 is PARTIAL at 33/35 profiles, with neural_vbs and paper_mlp missing on H100 GPU 0; A10 is EVALUATED as an analytical reference only. Receipts: A09 SHA-256 `2e3205ba46aaa00429450f65a2adae4c71999a10d59f5e155555669bdadc1961`; A10 SHA-256 `010d3ba48a1e75d1520861095afa6e97cab805985c62a3bce5cd34f5b698371a`; completion snapshot SHA-256 `b2c11f1c13fb7293b27fb1b03c4b552926761e09f650cc008e246735b1c09e05`. Targeted tests passed (3 passed, 20 deselected in 8.41s), compileall and `git diff --check` passed. Coordinator remains live; next scheduled fleet poll is due 09:52:15 UTC.

## 2026-11-30 10:05 UTC — Reauthenticated fleet check and auxiliary resume tests

- User confirmed Tailscale login. The existing detached `trackb-coordinator` remained live; its 10:02:27 UTC passive fleet poll completed with no host errors.
- Ledger reconciles to 309 logical jobs and 361 attempts: 281 `VERIFIED_COMPLETE`, 5 `RUNNING`, 8 `SCIENTIFIC_FAILURE`, 15 `BLOCKED_GATE`; no eligible pending/ready jobs. The five live jobs are B08 matrix runs on IIITD L40. The 15 B05 dependents remain gated because the stationary competence mean is 0.4616 against the preregistered 0.50 threshold. The eight numerical failures remain scientific outcomes; no unchanged retry or parameter change was authorized by evidence.
- No further launch was possible after connectivity returned: all remaining jobs are active, gate-blocked, or terminal scientific failures. The fleet poll summary does not persist per-device VRAM figures, so no current free-VRAM values are asserted.
- H100 A08 paper-inference PID 3206135 remained alive at 10:03 UTC and had not produced `B03-s2020-inference.json`; it was not restarted or duplicated.
- Corrected the targeted test environment to use Python 3.14 site-packages. Relevant auxiliary tests: 4 passed, 20 deselected (7.91 s); `compileall` and `git diff --check` passed. The immediately preceding failed invocation used an incorrect Python 3.12 site-packages path and is superseded by this passing run.
- Current code worktree remains dirty in the auxiliary runner, fleet runner, tests and verified-attempt sync receipt. No commit or source revision change was made while coordinator and training jobs remained live.

## 2026-11-30 10:22 UTC — Five-device VRAM snapshot

- The coordinator's 10:22:15 UTC all-host poll succeeded with no errors; the ledger remained 281 verified, 5 running, 8 scientific failures, 15 B05-gate-blocked, with no READY work.
- Read-only `nvidia-smi` memory telemetry at 10:22 UTC (MiB total / used / free): Mtech V100 UUID `GPU-4a3a716d-814a-aa0c-a7ae-9d05bc707ac9`: 32768 / 11346 / 21155; V100-server UUID `GPU-caa08ca6-bf93-0643-1e43-236d1b7eaaf9`: 32768 / 23940 / 8560; IIITD L40 UUID `GPU-3140fe39-ae53-5b09-cf69-c14d95dc252a`: 46068 / 16759 / 28736; H100 GPU0 UUID `GPU-cd9f5077-eca6-1005-ba3f-70c270c88cfa`: 95830 / 33129 / 62183; H100 GPU1 UUID `GPU-82a9af1f-2357-f050-8166-0dc1869e3cc9`: 95830 / 32476 / 62837. Aggregate free: 183471 MiB = 179.171 GiB.
- Free disk reported at the same check: Mtech 928288 MiB (root filesystem 92% used), V100 184862 MiB (95%), IIITD 5246958 MiB (24%), H100 7150869 MiB (66%); each exceeds the configured 20480 MiB floor. The RAM subquery had a shell-quoting error, so no host RAM values are recorded.
- Idle free VRAM does not make any logical run eligible: the only live training jobs remain the five B08 matrix jobs on IIITD. No other unique run is READY; launching would duplicate active work or bypass the B05 scientific gate.
- At 10:22 UTC H100 A08 paper inference PID 3206135 remained active (elapsed 5:56:29; CPU time 12:57:38); its JSON result still did not exist. Left it running without duplicate execution.
