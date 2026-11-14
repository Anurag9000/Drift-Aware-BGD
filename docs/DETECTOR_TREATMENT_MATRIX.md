# Drift-treatment matrices for independently calibrated CUSUM policies

The seven signal-subset stationary planners and the instantaneous-vs-
persistent calibration planners create **source** experiments. This
`plan-cusum-treatments` command creates the corresponding **drift**
treatment matrix AFTER each policy has its own frozen calibration,
independently passed stationary audit and passed closed-loop audit.

One invocation corresponds to exactly ONE frozen policy. It does not
change signal weights, posterior-KL evidence basis, temporal persistence
or CUSUM thresholds inside a plan. To compare two detector variants,
create two independently calibrated base configurations, then invoke this
command separately for each. All jobs retain the exact source-backed
BGD equations and one shared task-free classifier.

```bash
python -m drift_aware_bgd plan-cusum-treatments \
  --config configs/original_bgd_balanced_reference.json \
  --cusum-calibration results/calibration/variant_cusum.json \
  --cusum-audit results/calibration/variant_passive_audit.json \
  --closed-loop-audit results/calibration/variant_closed_loop_audit.json \
  --variant surprise_only \
  --seeds 901,902 \
  --rates 0,50,200,800,3200 \
  --severities mild,medium,strong \
  --methods none,proposal_selective \
  --plan-path results/plans/surprise_treatments.jsonl

# Two methods x five transition durations x three severities x two seeds.
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/surprise_treatments.jsonl --expected-jobs 60
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/surprise_treatments.jsonl --plan-only \
  --required-methods none,proposal_selective \
  --expected-jobs 60 --expected-strata 30
```

The same pattern applies to policy labels including `full`,
`surprise`, `posterior_kl`, `gradient`, the three pairwise evidence
subsets, `instantaneous`, and separately frozen
`kl_likelihood_only`. These are *labels*, not selectable algorithms:
the actual detector scientific identity comes from its frozen SHA256
artifacts, signal weights, KL basis, CUSUM thresholds and persistence.

Planning fails if any normalizer, threshold provenance, passive audit,
closed-loop audit or source-original BGD constraint is missing. Seeds
reserved for the confirmatory matrix or stationary calibration are
forbidden for exploratory detector treatment trials.

**Important:** if two policies use different thresholds, their false-alarm
operating points must be calibrated to comparable budgets and independently
audited before causal performance conclusions. A planned experiment is not
an executed test. The original frozen VG-BGD proposal remains separate.
