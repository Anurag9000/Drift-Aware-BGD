# Frozen-detector VG-BGD gate study generation

The gate studies are **exploratory**, not the frozen primary four-method
VG-BGD comparison. The original `proposal_selective` remains available
without any gate-equation change.

- gate_shapes: 3 rates x 3 severities x 6 gate/global methods per seed
- gate_floor: 3 selective floors per seed
- gate_strength: 3 strengths x 2 global/selective methods per seed
- gate_power: 4 exponents per seed
- gate_threshold: 3 threshold settings per seed

Plans are generated using source-original BGD and an enabled three-signal
CUSUM requiring a frozen calibration document, independently passed passive
audit, and passed closed-loop stationary audit. These dependencies are
checked structurally and do not replace loading/validating the associated
immutable artifacts before running.

Example (using a complete frozen, audited proposal configuration):

```bash
python -m drift_aware_bgd plan-gate-study \
  --config results/frozen_proposal_reference.json \
  --study gate_shapes --seeds 901,902 \
  --plan-path results/plans/gate_shapes.jsonl
```

No training occurs at plan time. Strength-matched gates can inject
different actual cumulative Q, so publication claims need a separate
budget-matched comparison and reported process-noise measurements.
