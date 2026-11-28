# Pre-primary Gaussian sanity study analysis

Generated from the completed 100-job plan and the full integrity receipt. This is a BGD-only, pre-primary sanity/identifiability analysis; it is not a VG-BGD comparison or confirmatory hypothesis test.

## Provenance and execution

- Plan: `results/research_recovery/preprimary_gaussian_sanity_20261127.jsonl` (SHA-256 `cc238442c61b8c3ee262ec408ced6cff15ead9cf033db0e08fbce7d00c9afdde`).
- Scheduler event ledger: `results/research_recovery/gaussian_vram_scheduler_events_20261127.jsonl` (SHA-256 `c877d0af9750acdafdef0e8b59cf22db8a946be3300285a14c80d787c8cb1336`).
- Full run integrity receipt: `results/research_recovery/preprimary_gaussian_integrity_100_20261127.json` (SHA-256 `02febd3624cfd9379e023184d482bc0a48eefb14da5cbb8bf37e4d78ceb37c07`).
- Planned / terminal / zero-exit / fully validated runs: 100 / 100 / 100 / 100.
- Validation failures: 0. All jobs: original BGD, summed-loss reduction, batch size 128, 20,000 updates, diffusion mode none.
- Design: 80 rate-by-magnitude runs at R=0, 50, 200, 800 and shift scales 0.5, 1.0, 2.0, 4.0 (16 cells, five seeds each), 15 stationary-noise controls, and 5 identical-distribution chunk controls. The proposal target also includes R=3200; this 100-run sanity plan does not include that setting.
- All balanced-grid runs had exactly 512000 examples per domain; maximum observed per-domain deviation was 0 examples.
- Mean recorded wall time per run: 5517.1 seconds. The scheduler ran at measured-VRAM-admitted concurrency; see the event ledger for admission history.

## Interpretation limits

The independent unit is the training seed, with five seeds per cell. The analysis reports seed-level data, cell summaries, percentile bootstrap intervals, and paired seed-level differences. It does not treat minibatches as independent observations, compute confirmatory p-values, or claim the five-seed intervals settle the hypotheses. The bootstrap intervals are descriptive with only five resampling units. Detection and rate diagnostics use evaluator-only truth and remain exploratory. No VG-BGD, matched-Q, detector-calibration, or proposal primary-comparison result is present in this study.

## Balanced rate-by-magnitude grid

| R steps | shift scale | n | mean NLL | mean retention AUC | final forgetting | final accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 5 | 0.10457 | 0.88298 | 0.00835 | 0.88068 |
| 0 | 1 | 5 | 0.10538 | 0.88034 | 0.01435 | 0.87624 |
| 0 | 2 | 5 | 0.10763 | 0.86914 | 0.03275 | 0.86016 |
| 0 | 4 | 5 | 0.11275 | 0.84461 | 0.06675 | 0.83124 |
| 50 | 0.5 | 5 | 0.10457 | 0.88283 | 0.00985 | 0.88028 |
| 50 | 1 | 5 | 0.10538 | 0.88017 | 0.01620 | 0.87540 |
| 50 | 2 | 5 | 0.10765 | 0.86905 | 0.03460 | 0.85968 |
| 50 | 4 | 5 | 0.11287 | 0.84405 | 0.06885 | 0.83100 |
| 200 | 0.5 | 5 | 0.10461 | 0.88320 | 0.00950 | 0.88076 |
| 200 | 1 | 5 | 0.10543 | 0.88025 | 0.01575 | 0.87604 |
| 200 | 2 | 5 | 0.10778 | 0.86897 | 0.03480 | 0.86008 |
| 200 | 4 | 5 | 0.11339 | 0.84416 | 0.06825 | 0.83156 |
| 800 | 0.5 | 5 | 0.10467 | 0.88306 | 0.01010 | 0.88040 |
| 800 | 1 | 5 | 0.10560 | 0.88034 | 0.01590 | 0.87604 |
| 800 | 2 | 5 | 0.10838 | 0.86987 | 0.03470 | 0.86036 |
| 800 | 4 | 5 | 0.11545 | 0.84587 | 0.06755 | 0.83240 |

## Descriptive response-surface summaries

These averages pool the five seed-level results over the other grid factor for compact description; they are not independent-cell tests.

Magnitude summaries:

| shift scale | runs across rates | mean NLL | retention AUC | final forgetting |
|---:|---:|---:|---:|---:|
| 0.5 | 20 | 0.10460 | 0.88302 | 0.00945 |
| 1.0 | 20 | 0.10545 | 0.88028 | 0.01555 |
| 2.0 | 20 | 0.10786 | 0.86926 | 0.03421 |
| 4.0 | 20 | 0.11361 | 0.84467 | 0.06785 |

Transition summaries:

| R steps | runs across magnitudes | mean NLL | retention AUC | final forgetting |
|---:|---:|---:|---:|---:|
| 0 | 20 | 0.10758 | 0.86927 | 0.03055 |
| 50 | 20 | 0.10762 | 0.86903 | 0.03238 |
| 200 | 20 | 0.10780 | 0.86915 | 0.03208 |
| 800 | 20 | 0.10853 | 0.86978 | 0.03206 |

Across the 80 balanced runs, evaluator-only population-rate Pearson correlation had median 0.02364 and range [-0.00613, 0.40080]; Spearman correlation median was 0.01944. Rate-change average precision had median 0.02779. These are exploratory diagnostics over run summaries, not validated online detection performance. The grid recorded 56 alarm events and 8 stable false alarms over 1503840 stable updates (weighted 0.00532 per 1,000).

## Stationary negative controls

Across the 15 stationary-noise runs, 0 stable false alarms occurred over 300000 stable updates (weighted 0.00000 per 1,000 updates). Across the five identical-distribution chunk runs, 0 stable false alarms occurred over 100000 stable updates (weighted 0.00000 per 1,000 updates).

| Control | setting | n | mean NLL | retention AUC | stable false alarms / 1,000 |
|---|---:|---:|---:|---:|---:|
| stationary_noise | 0.05 | 5 | 0.10845 | NA | 0.00000 |
| stationary_noise | 0.1 | 5 | 0.12080 | NA | 0.00000 |
| stationary_noise | 0.2 | 5 | 0.16607 | NA | 0.00000 |
| stationary_chunks | chunk1000 | 5 | 0.10416 | NA | 0.00000 |

Retention AUC is unavailable for these stationary controls because only domain 0 was acquired and there are no historical domains to score. Accuracy on unseen domains is not a substitute for historical retention.

## Artifacts

- `run_level.csv`: all 100 run records and seed-level outcomes, including exposure counts, evaluator-only rate diagnostics, false alarms, retention, and provenance IDs.
- `balanced_condition_summary.csv`: 16 rate-by-magnitude cells with means, standard deviations, ranges, and descriptive seed-bootstrap intervals.
- `paired_seed_contrasts.csv`: paired comparisons for transition duration versus abrupt changes and magnitude versus shift scale 0.5, with seed-level deltas and descriptive bootstrap intervals.
- `stationary_negative_control_summary.csv`: separate summaries for each noise level and chunk control.
