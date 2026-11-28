# Independent metric recomputation: completed Track A recurrence runs

Evidence: track_a_completed_run_metric_recomputation_20261124T1941IST.json

Created on the server at 2026-11-24T19:43:23.672573+05:30. This includes only the five currently validated completed runs in the recurrence cohort; it is not a campaign-wide analysis or a confirmatory comparison.

| Run | Steps | Prequential NLL | Accuracy | Brier | Eq. 20 mean forgetting | Retention AUC | Provenance |
|---|---:|---:|---:|---:|---:|---:|---|
| path0120-H1000-R200/none/seed_9706 | 4600/4600 | 0.165662979969 | 0.951623641304 | 0.0737067674188 | 0.005 | 0.960277430556 | pass |
| path010-H1000-R0/none/seed_9709 | 3000/3000 | 0.186344619424 | 0.9456875 | 0.0815137024902 | 0 | 0.94775 | pass |
| path010-H2000-R0/none/seed_9708 | 6000/6000 | 0.124704396365 | 0.964744791667 | 0.0544994098632 | 0.003 | 0.9518125 | pass |
| path0120-H1000-R200/none/seed_9708 | 4600/4600 | 0.153438184665 | 0.954932065217 | 0.0691259342845 | 0.0015 | 0.961105208333 | pass |
| path010-H1000-R200/none/seed_9709 | 3400/3400 | 0.153507751644 | 0.954866727941 | 0.0690016098342 | 0 | 0.960075 | pass |

## Reconciliation scope

Arithmetic mean of logged per-step prequential_nll, prequential_accuracy, and prequential_brier. This checks trace aggregation, not the underlying per-example predictive calculation.

For each summary.historical_domain_ids entry, maximum evaluation accuracy at or after the recorded reference_step minus final evaluation accuracy; aggregate over the same historical-domain ids.

Trapezoidal integration of evaluation accuracy against actual evaluation step from reference_step to final evaluation, divided by elapsed steps.

All five runs report completed; all run summaries and manifests agree on source fingerprint and completed checkpoint record; checkpoint and trace hashes match their attestations. Individual hashes and boolean checks are in the JSON evidence. Four unique scientific conditions are represented: one has two independent seeds (9706 and 9708), while each of the other three has one. The two-seed cell remains exploratory and too small for a confirmatory claim.


## Matched two-seed cell

The identical scientific condition ID is shared by recurrence/path0120-H1000-R200 seeds 9706 and 9708; the frozen configs differ only by output path and training/transformation seed fields. Descriptive mean (sample SD):

- mean_prequential_nll: 0.159550582317 (0.00864423565813)
- mean_prequential_accuracy: 0.953277853261 (0.00233940898395)
- mean_prequential_brier: 0.0714163508517 (0.0032391381728)
- mean_final_forgetting: 0.00325 (0.00247487373415)
- mean_retention_auc: 0.960691319444 (0.000585327279982)

This two-seed estimate is descriptive, not confirmatory. Values and condition identity are recorded in the JSON.
