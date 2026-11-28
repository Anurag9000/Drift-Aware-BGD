# Track B mechanism-to-source audit

Static source inspection identifies preexisting mechanisms and additions. This is not a completed test execution receipt.

| Requirement | Mechanism |
|---|---|
| BGD and source integrity | upstream/bgd_original, upstream_adapter.py, optim.py, verify_upstream_integrity.py |
| Balanced/dwell/switch/return/pulse/shape and exact exposure | schedule.py, data.py, evaluation_schedule.py, exposure accounting, archived B01 configs |
| Gaussian TV/mean shifts | gaussian_benchmark.py; new nuisance/conditional generator and label semantics |
| Rotation and CIFAR | data.py, schedule.py, cifar_corruptions.py; explicit endpoint configs and CIFAR competence gate |
| Corruption control | track_b_mechanisms.py, data.py, training.py, experiments.py; deterministic private counter-RNG, clean evaluation and count audit |
| Original optimizer diagnostics | track_b_mechanisms.py, config.py, training.py; antithetic, FP64, frozen std, uniform scaling, mean-only; source equations unchanged for standard variant |
| SGD matched scale | track_b_update_stats.py and B15 training-only binding, B11 ledger |
| Original-paper reference | upstream_adapter.py, paper_profile.py, historical_inference.py |
| External Bayesian methods | foo_vb_matrix.py, vbs_experiment.py, pinned upstream verification and separate B14 shared baseline |
| Passive detection | track_b_passive.py, proposal_thresholds.py, proposal_detector.py; passive records and disjoint B10 cohorts |
| Exact Bayesian and fundamental limits | track_b_toys.py |
| Checkpoint importance/interference/inference | track_b_evidence.py |
| Evidence aggregation and adaptation | scripts/run_track_b_auxiliary.py, metrics.py |
| Fleet orchestration | scripts/track_b_worker.py, scripts/track_b_fleet.py, scripts/run_track_b_fleet.sh |
| Ledger verification | track_b_plan.py, configs/track_b/jobs.jsonl, manifest.json, auxiliary_jobs.json |
| Tests | test_track_b_mechanisms.py, test_track_b_plan.py, test_track_b_fleet.py, test_track_b_toys.py, test_track_b_integration.py |

The full original proposal, archived results and existing test suite remain authoritative historical evidence. The new 296-run reduced design trades exhaustive factorial replication for targeted comparisons and cheap auxiliary experiments. It is not a guarantee of five surviving seeds, complete confirmatory coverage, or positive results. Direct remote runtime validation is still required; do not bypass failing tests or missing prerequisites.
