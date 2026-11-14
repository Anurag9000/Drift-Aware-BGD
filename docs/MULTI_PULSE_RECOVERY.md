# Repeated temporary drift: A→B→A→B→A and A→B→A→C→A

This exploratory extension uses the existing **custom-visits** environment
rather than changing the frozen A→B→A primary pulse definition. It is
therefore independently labelled and never silently pooled with the
single-pulse `transient_recovery` metric.

## Factorial

```bash
python -m drift_aware_bgd study-plan \
  --study multi_pulse_recovery \
  --config configs/reference.json \
  --seeds 901,902 \
  --methods none,constant,uniform,selective \
  --plan-path results/plans/multi_pulse_recovery.jsonl

python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/multi_pulse_recovery.jsonl \
  --expected-jobs 192
```

The **24** environment conditions comprise two five-visit source paths
(0-1-0-1-0 and 0-1-0-2-0), two away-domain stable holds (50 and 200
minibatches), three transition ramps (0, 50, 200), and two severities
(mild/strong). Paired two-seed, four-method execution therefore
requires **192** jobs. The full horizon is held fixed. The remaining
stable exposure is distributed across three visits to home domain 0.

Holding the horizon fixed while varying away-domain visits and ramps
necessarily changes available home-domain stable dwell. This is an
explicit scientific coupling, **not** an exposure-balanced RQ1 design.

## Evaluation semantics

The evaluator-only `multi_excursion_recovery` summary identifies
each completed outbound/return pair. For every episode:

- The home-domain reference is the last held-out evaluation at or
  before its own outbound onset.
- Damage is measured only during the current away-domain excursion.
- Early proficiency is measured before the current return transition.
- Post-return recovery must occur after return-transition completion.
- The episode's observation window **ends at the next outbound onset**;
  later success cannot be credited to an earlier excursion.
- Two consecutive above-threshold evaluations are required by default.
- A lack of confirmed recovery is explicitly right-censored. A lack
  of follow-up is labelled `not_observed`, not a zero-delay recovery.

The full completed-run validator independently recomputes each event
from committed held-out evaluations and event boundaries. The
aggregated CSV preserves excursion count, recovered count, censored
count, observed recovery delay and mean damage as separate columns.
Missing recovery delays are never interpreted as zero.

## Limits

The algorithm accepts complete even-length sequences of a shared home
domain alternating with other domains. Arbitrary task graphs or
unpaired events are rejected as not applicable. This is a deliberate,
transparent restricted research design rather than a general event
graph solver.

The numerical outputs are **source-coded but have not been produced
by a verified complete research run**. Thresholds and persistence
must be selected on validation data and frozen before test evaluation.
