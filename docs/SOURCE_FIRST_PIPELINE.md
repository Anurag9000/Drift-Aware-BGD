# Source-first scientific execution pipeline

Use `bash scripts/run_source_first_pipeline.sh <mode>` from a clean, fully installed repository checkout. Set `DEVICE=cuda` to require GPU execution. No external service is required except downloading the public benchmark datasets. Outputs are always written into `results/` and must not be manually edited.

| Mode | Actual action |
|---|---|
| verify | Run the three upstream integrity verifiers, compile source, execute the complete pytest suite, write the requirement audit, run the synthetic integration and matrix FOO-VB smoke suites; stop on first failure |
| calibrate | Verify, fit CUSUM normalizers (9701), select CUSUM thresholds (9703–9705), run a no-retuning stationary audit (9706–9707), run the active closed-loop stationary audit (9720, 9721), then fit matched injected-Q budget (9702, 9710, 9711); stop on any failed gate |
| pilot | Verify, require all four frozen calibration and audit files (CUSUM, passive audit, closed-loop audit, injected-Q budget), plan 12 engineering jobs using seed 901, execute `LIMIT` jobs |
| primary | Verify, require all four frozen calibration and audit files, plan 300 paired confirmatory jobs using frozen scientific seeds 41–45, execute `LIMIT` jobs |
| paper | Verify, run the modern source-original ten-domain historical emulation; this is not a bitwise 2019 reproduction |

`pilot` runs one job by default (`LIMIT=1`). `primary` runs all 300 jobs by default (`LIMIT=0`) on the held-out test split, so set a positive `LIMIT` to run only part of it. Failures keep their seed and configuration identity; they must not be replaced based on accuracy. The runner refuses inconsistent completed manifests and hash mismatches.

Calibration sources must be complete, distinct-seed, validation-only streaming runs. These are independent random-seed replicates; they are NOT guaranteed to use disjoint underlying MNIST examples. The detector source comes from stationary seed 9701; the injected process-noise budget comes from three separate validation streams (seeds 9702, 9710 and 9711). Both frozen documents are bound to the exact code source fingerprint. Any implementation change invalidates their use until calibration is repeated on the new revision.

The command is provided as executable infrastructure. It has not been run on the user's GPU/server in this chat and makes no scientific performance claim.

The `verify` mode stores synthetic smoke outputs under a source-fingerprint-specific directory, so repeating the stage cannot reuse pre-change results. The smoke suite also checks the saved source fingerprint and refuses stale results rather than treating them as verified.

### Independent stationary false-alarm threshold calibration

The calibration stage trains stationary threshold references with seeds 9703, 9704 and 9705 and calls the detector fitter with each directory. Its normalizer-fit stream (9701) and threshold-fit streams have disjoint RNG seed identities, not disjoint benchmark image pools. The fitter replays the causal three-signal CUSUM and selects the least conservative prespecified candidate meeting both at most one alarm event per 1000 stationary minibatches and at most 5% false active-time occupancy. A confirmatory `proposal` plan now fails if this independent threshold-calibration evidence is absent.

**Evaluation isolation:** engineering `pilot` jobs run with `--eval-split validation`. The final `primary` scientific matrix runs with `--eval-split test`, which is never used to fit the CUSUM normalizer, alarm thresholds, or constant process-noise budget. The run-plan interface checks evaluation-split identity before reusing previously validated results.

### Calibration staging configuration (corrected)

The budget validation JSON deliberately stores `diffusion.mode=none` and an uncalibrated, disabled detector so `RunConfig.load` can validate it before any CLI overrides. The `calibrate` script activates `--method proposal_selective` **together with** the frozen `--cusum-calibration` on the actual validation run. This is a configuration-loading requirement, not an ablation of the proposed diffusion method. Regression tests cover both the staging and combined activated configuration.

### Three disjoint stationary threshold holdouts

The source-first calibration now runs three independent stationary validation streams with seeds **9703, 9704, and 9705**, each 1000 updates. It fits normalizers only on seed 9701, then selects a CUSUM threshold using all three held-out runs. Confirmatory planning fails unless the frozen detector document records at least three distinct holdouts totaling at least 3000 observations. This improves replication, but empirical threshold selection still does not guarantee a population false-alarm rate under temporal dependence.

### Independent no-retuning stationary audit

CUSUM threshold selection uses seed 9701 for normalizers and 9703–9705 for tuning. After freezing that document, an independent audit uses seeds 9706 and 9707 (each 1000 stationary minibatches), neither of which can alter the selected thresholds. The `audit-cusum` command produces a PASS/FAIL result bound to the source revision and the SHA256 of the frozen CUSUM calibration; a failed audit stops the pipeline rather than automatically retuning the detector. A proposal confirmatory job requires both the selected threshold artifact and a matching passed audit. These are independently seeded streaming replicates, not disjoint MNIST example pools, and the observed audit rate does NOT guarantee a population false-alarm bound.

### Independent-seed injected-process-variance budget

The matched constant-Q control is now fitted to pooled empirical mean added variance from **three** independent-seeded selective VG-BGD validation streams (9702, 9710, 9711), each with 2000 minibatches and the same frozen detector calibration and no-retuning audit. The budget document checks complete run-config hashes, unmodified original BGD, unique model/stream seeds, shared process-noise settings, and identical detector provenance. It records individual mean-Q values and their between-run spread. Confirmatory planning refuses budgets with fewer than 3 sources or fewer than 6000 validated minibatches. These draws use independently seeded trajectories but may reuse underlying MNIST training examples; no claim of example-disjoint sampling is made.

### Active stationary feedback audit (new)

The passive no-retuning detector test is insufficient to certify an adaptive model: posterior diffusion can change later KL evidence and induce feedback. After the passive audit, the pipeline trains source-original active proposal-selective VG-BGD on distinct stationary seeds 9720 and 9721 with the thresholds held fixed. The `audit-closed-loop` command independently reads the actual prequential output and rejects (i) stationary alarm rate above the frozen limit, (ii) false alarm-active occupancy above 5%, or (iii) mean injected variance above 5% of the maximum configured per-step process-variance budget. The third condition detects continuous sub-alarm diffusion. A PASS document is SHA256-bound to the frozen CUSUM calibration, passive audit, source revision, and source run manifests. It is required for the confirmatory matrix; an audit failure stops the pipeline without retuning any parameters.

### Restartable stage executions

The source-first runner now invokes `ensure-run` instead of one-shot `run` for each single reference experiment. A completed output is reused only after its manifest config SHA, evaluation split, code SHA, and full scientific traces have been validated. An incomplete job with a valid checkpoint is automatically resumed. Mismatched, corrupted, or incomplete-without-checkpoint outputs are rejected rather than overwritten. Frozen calibration and audit documents are created immutably: the script passes `--reuse-if-valid`, so rerunning `calibrate` reuses a document only when it regenerates byte for byte and fails otherwise; it never overwrites one.
