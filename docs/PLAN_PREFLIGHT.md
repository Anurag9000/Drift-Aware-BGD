# Non-training experiment plan preflight

`preflight-plan` checks every job's configuration, schedule length,
exact total source exposures, intentional balanced/unbalanced status,
transition event bounds, evaluator checkpoints, first-acquisition
references, drift-rate measurement units, paired source plan identities,
and minimum training/prediction Monte Carlo sample counts.

No data is downloaded. No neural model is trained or evaluated. The
preflight uses evaluator-only generating-source metadata solely to
inspect the planned experimental design.

```bash
python -m drift_aware_bgd preflight-plan \
 --plan-path results/plans/gaussian_magnitude.jsonl \
 --expected-jobs 64 --output results/preflight_gaussian.json
```

A validated plan is not equivalent to a completed scientific run. A final
confirmatory publication must additionally pass dataset identity,
calibration, checkpoint, trace, replay, matched method, and statistics
audits. `--expected-jobs` should come from a frozen suite specification;
otherwise deleting all jobs of a factor is not automatically detectable.
