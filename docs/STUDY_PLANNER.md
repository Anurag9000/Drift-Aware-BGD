# Focused RQ1 exploratory study planning

The `study-plan` command creates deterministic manifests only. It does NOT
download data, train or evaluate models. The existing source-first primary
300-job confirmatory proposal stage is left untouched.

Available separate study strata:

- ramp_shapes: 3 durations × 3 ramps × 4 exploratory methods × seeds
- fixed_hold: 5 durations × 4 methods × seeds; total exposure varies with R
- recurrence: 2 explicit paths × 2 hold durations × 2 transition durations
  × 4 methods × seeds
- transients: 4 pulse durations × 4 methods × seeds

Example:

```bash
python -m drift_aware_bgd study-list
python -m drift_aware_bgd study-plan --study fixed_hold \
  --config configs/reference.json --seeds 901,902 \
  --plan-path results/plans/fixed_hold.jsonl
# This is a planning artifact; evaluate on validation for exploration:
python -m drift_aware_bgd run-plan \
  --plan-path results/plans/fixed_hold.jsonl --limit 1 --eval-split validation
```

By default `study-plan` uses the exploratory none/constant/uniform/selective
family; proposal-specific methods may be requested explicitly only with frozen
CUSUM calibration, passive/active audit evidence and budget artifacts.
Do not treat exploratory results as frozen confirmatory evidence. The run
scheduler's environment seed and transform seed are paired across methods.

The fixed-H and recurrence schedules are explicitly nonbalanced exposure
experiments and must not be pooled with balanced study results.

## Analytic Gaussian rate–magnitude grid

The `gaussian_magnitude` suite varies four shift scales (0.5, 1, 2, 4)
and four transition lengths (0, 50, 200, 800) with four exploratory BGD
methods and independently seeded replicates. Use
`--config configs/gaussian_reference.json`. This is a focused population
joint-(x,y) shift experiment, not a replacement for MNIST.

```bash
python -m drift_aware_bgd study-plan \
 --study gaussian_magnitude --config configs/gaussian_reference.json \
 --seeds 901,902 --plan-path results/plans/gaussian_magnitude.jsonl
```

## CIFAR-10 corruption/rate exploration

The `cifar_corruption` suite generates five supported corruption families ×
two severities × three transition durations, with four exploratory BGD
methods per seed (120 planned jobs per seed). It uses the separate
`configs/cifar10_reference.json` CNN protocol. Download/training of the
real CIFAR dataset have not been executed during code implementation.

```bash
python -m drift_aware_bgd study-plan --study cifar_corruption \
 --config configs/cifar10_reference.json --seeds 901 \
 --plan-path results/plans/cifar10_corruption.jsonl
```
