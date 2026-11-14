# RQ4: transient drift damage and home-domain recovery

A temporary A→B→A source excursion is not just another
stationary-to-stationary shift. The earliest source A may lose
competence while learning B, regain that competence *before* A returns,
recover *after* A returns, or remain below the reference at the end of
the observed stream. These are distinct observable outcomes.

## Predeclared factors

```bash
python -m drift_aware_bgd study-plan \
  --study transient_recovery \
  --config configs/reference.json \
  --seeds 901,902 \
  --methods none,constant,uniform,selective \
  --plan-path results/plans/transient_recovery.jsonl

python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/transient_recovery.jsonl \
  --expected-jobs 144
```

The default study has 3 *pulse stable durations*
(10, 50, 200 minibatches), 3 *transition-ramp durations*
(R=0, 50, 200), 2 severities (mild/strong), 2 exploratory
seeds, and 4 methods: 3×3×2×2×4=144 jobs. Each has exactly
two source transitions, A→B and B→A; the original two-domain
source identities and fixed total horizon are maintained.

A design is refused if pulse duration plus both ramps and at least
two required stable slots exceeds the configured total horizon.
The A/B/A visit duration is deliberately distinct from the ramp
duration. Changing pulse duration at fixed horizon also changes
outer stable dwell, and the report should note this confound.

## Evaluation-only damage and recovery definitions

Let `A_pre` denote the last held-out accuracy on A at or
before the **first** A→B onset (zero-based environment start).
Let `A_min` be the minimum held-out A accuracy during the
excursion, ending at the beginning of the B→A return ramp. Define:

```text
maximum_transient_damage   = max(0, A_pre - A_min)
pre_return_damage          = max(0, A_pre - A_just_before_return)
recovery_threshold         = max(0, A_pre - 0.02)
```

The code also records time-weighted A-accuracy deficit during
the excursion, per-snapshot counts and the original timing of
maximal damage. It uses only scheduled held-out evaluations,
not training examples or environmental task IDs delivered to BGD.

If A accuracy is already above the prespecified threshold before
B→A begins, status is `already_at_reference_before_return`.
This is **not** credited as new learning upon returning to A.

Otherwise the detector looks for **two consecutive held-out
evaluations** at or above threshold, *after the return transition
has completed*. The first such evaluation is the attainment
timestamp; the second confirms persistence. The delay is measured
from the end of the return ramp, in completed minibatch updates.

- `attained`: independently measured and confirmed recovery.
- `right_censored`: return was followed up, but no confirmed
  recovery occurred before observation ended.
- `not_observed`: no eligible post-return held-out evaluation.
- `already_at_reference_before_return`: A was proficient before
  the return; does not count as a recovery event.

These statuses must never be recoded as zero recovery delay.
A lack of held-out evaluation *during* the pulse makes the
transient damage unavailable; it must not be inferred as zero.

## Outputs and integrity

Completed run `summary.json` includes `transient_recovery`
for pulse scenarios, or an explicitly labeled not-applicable
status otherwise. The independent completed-run validator
reconstructs the same event-censored recovery metrics from the
held-out evaluator trace and schedule and rejects altered summaries.

`aggregate` emits pulse damage, before-return damage, deficit
AUC, recovery status, confirmed delay, and already-recovered
flags as separate columns. Nonnumeric and missing delay values
are intentionally not coerced to zero.

## Scientific boundaries

This captures performance **during** and **after** drift but
does not prove causal task detection or reduced forgetting.
Compare paired seeds, fixed source/ramp/horizon conditions,
validation-selected diffusion policies, error bars and actual
injected-Q budgets. Do not choose hyperparameters from the
confirmatory test set; distinguish exploratory pulse studies
from the 300-job predeclared primary VG-BGD matrix.

Implementation is committed with unit tests. No full GPU pulse
study or statistically supported effect is claimed from these
source changes alone.
