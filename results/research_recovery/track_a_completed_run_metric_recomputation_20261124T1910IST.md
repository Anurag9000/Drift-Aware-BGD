# Independent metric recomputation: completed Track A runs

Evidence data: [track_a_completed_run_metric_recomputation_20261124T1910IST.json](track_a_completed_run_metric_recomputation_20261124T1910IST.json)

Created on the server at 2026-11-24T19:11:32.839409+05:30. This audits three completed runs only; it is not a campaign-wide analysis or a confirmatory comparison.

| Run | Steps | Prequential NLL | Accuracy | Brier | Eq. 20 mean forgetting | Retention AUC |
|---|---:|---:|---:|---:|---:|---:|
| path0120-H1000-R200/none/seed_9706 | 4600 | 0.165662979969 | 0.951623641304 | 0.0737067674188 | 0.005 | 0.960277430556 |
| path010-H1000-R0/none/seed_9709 | 3000 | 0.186344619424 | 0.9456875 | 0.0815137024902 | 0 | 0.94775 |
| path010-H2000-R0/none/seed_9708 | 6000 | 0.124704396365 | 0.964744791667 | 0.0544994098632 | 0.003 | 0.9518125 |

## Verification

- All three runs report completed; prequential trace rows match completed steps (4600, 3000, 6000).
- Recomputed aggregate prequential means match the saved summaries with maximum absolute difference {max(abs(m['delta']) for r in d['runs'] for m in r['prequential'].values()):.3g}.
- Recomputed per-domain peak, final accuracy, Equation 20 forgetting, and time-weighted retention AUC match saved values exactly for the evaluated historical domains.
- Input SHA-256 digests for each summary and raw trace are recorded in the JSON evidence file.

## Interpretation limits

Arithmetic mean of each logged per-step prequential_nll, prequential_accuracy, and prequential_brier field; validates aggregation from trace values, not the underlying per-example predictive calculation.

For each summary.historical_domain_ids entry, maximum evaluation accuracy at or after that domain's recorded acquisition/reference_step minus final evaluation accuracy; compare per-domain values to summary and average over the same historical-domain set.

Trapezoidal integration of evaluation accuracy against actual evaluation step from reference_step through final evaluation, divided by elapsed steps; compare per-domain values to summary.

## Provenance verification

For each of the three runs, the saved manifest and summary both report completed status; step totals agree; source fingerprints and checkpoint records agree; the checkpoint SHA-256/size matches its attestation; and SHA-256/size for prequential, evaluation, and environment-truth traces match the summary's recorded digests. Per-run verification booleans and hashes are in the JSON evidence.

- Current working-tree source fingerprint at provenance review: 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa. It matched all three run fingerprints. The dirty optim.py change is included in this fingerprint, so these runs were recorded against that same package-source fingerprint. This does not identify the Git commit alone; it attests source content.
