# Track A paired seed expansion: analysis contract

**Registration date:** 2026-11-28, before the supplemental cohort has completed.

**Frozen plan:** `results/research_recovery/track_a_supplemental_seed_expansion_20261127.jsonl`  
**Manifest:** `results/research_recovery/track_a_supplemental_seed_expansion_20261127_manifest.json`  
**Scope:** 67 original Track A BGD conditions, each run at training seeds 9711-9715 and matched stream-transformation seeds 109711-109715 (335 planned jobs).

## Scientific scope

This is a paired, original-source BGD characterization expansion. It preserves the original 360-slot roster and its failed attempts. It is not a replacement roster, detector calibration, process-Q experiment, VG-BGD comparison, or confirmatory test of a proposal hypothesis. It does not satisfy the failed B128 calibration gate.

The five new seeds are crossed over every condition so that the supplemental cohort is balanced. The analysis will report the original roster and the new cohort separately, then provide a clearly labeled descriptive pooled summary. The original roster's 249 validated outputs will be de-duplicated by condition and seed using the existing v6 provenance-aware selection; repeated attempts and failures will remain visible in the attempt table.

## Admission and integrity requirements

Analysis begins only after the scheduler records a terminal event with all 335 planned indices finished and no queued jobs. Any resource or execution failure that leaves a job without a terminal scientific outcome must be resolved with a fresh isolated output path, unchanged seed and unchanged scientific configuration; both attempts remain in the ledger. Numerical failures remain outcomes and are not retried under altered optimizer semantics.

For each successful-exit job, run the repository's full `validate_run()` check, including completed traces, checkpoint attestation, plan/config consistency, and current source fingerprint. Report scheduler exit status and scientific validation status separately. Reverify the frozen plan, data receipt, schedule receipt, scheduler script, event log, and every output hash in a versioned manifest.

## Planned summaries

1. Job-level table for all 335 planned jobs with condition, seed, output directory, scheduler classification, return code, validation result, completed steps, and failure details.
2. Per-condition new-cohort sample count and mean, standard deviation, and median for complete-stream prequential NLL, prequential accuracy, prequential Brier, retention AUC, final forgetting, final all-domain accuracy, calibration, posterior scale, and runtime where present.
3. Per-condition seed rows and sampled trajectories, preserving the seed as the experimental unit.
4. A separate pooled Track A table combining one provenance-valid trajectory per condition and seed from the original cohort and all valid supplemental trajectories, with explicit cohort membership and failures reported beside denominators.
5. Coverage table showing planned, terminal, valid, failed, and effective seed counts for every condition. Report cells below five valid seeds without suppressing their failures.

## Statistical limits

The primary output is descriptive. Minibatches, evaluations, and domains within a run are not independent replicates. Do not compute minibatch-level p-values. Do not claim a VG-BGD benefit, detector validity, or confirmatory support from this BGD-only cohort. If a later proposal-level inferential analysis is justified by a passed calibration gate, reconcile its hypothesis family, paired test, multiplicity control, and required seed count before using these results as confirmatory evidence.

## Interpretation

The expansion can improve estimates of original BGD's condition-level variability and expose how often the original numerical instability recurs across independent seeds. It cannot repair an unstable registered seed, erase the original failure rate, or authorize any downstream gated stage. All final conclusions must be tied to the validated per-seed outputs and versioned report manifest.
