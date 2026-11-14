# RQ2: causal detector operating curves and onset sensitivity

`audit-detector-curve` is **read-only**. It replays fixed threshold
choices on detector signals previously committed at each prequential
minibatch. It does not retrain, recompute the optimizer, select a new
algorithm or feed hidden environment truth to the learner.

Example for a completed, independently valid BGD source run:

```bash
python -m drift_aware_bgd audit-detector-curve \
  --run-dir results/validated_source_run \
  --signal volatility \
  --thresholds .1,.2,.3,.4,.5,.6,.7,.8,.9 \
  --onset-tolerances 0,25,100,200 \
  --warmup 100 --cooldown 20 \
  --output results/diagnostics/volatility_operating_curve.json
```

Supported causal, recorded signal choices are:

- `volatility` — completed detector's volatility score at update t.
- `rate_proxy` — completed, nonoracle estimated drift-rate proxy.
- `positive_surprise_z` — `max(0, surprise_z)` for one-sided increases.
- `applied_volatility` — strength actually passed to process diffusion.
- `lagged_posterior_kl` — previous update's posterior KL contribution.

For the first batch, missing lagged KL is explicitly treated as an
unavailable initial value (zero for a one-sided threshold). Unexpected
missing lagged KL later is an error, not silently filled.

For every prespecified threshold and onset tolerance, the report gives:

- One-based rising-edge alarm timestamps.
- Causal one-to-one matched event recall, precision and F1.
- Mean matched detection delay in completed minibatches.
- Unmatched alarms per 1,000 total minibatches.
- False alarms per 1,000 truly stable, evaluator-defined minibatches.
- Number of eligible stable observations and total alarms.

Threshold crossings are computed without future values. Onset and
stability annotations come only from the separate evaluator schedule
**after** all predictions have been committed. Multiple transitions
have disjoint event-matching windows.

## Do not confuse operating curves with training-time detectors

An arbitrary threshold on the logged `surprise_z` or volatility is not
necessarily equivalent to the model's original EMA/CUSUM state machine.
The replay controls are signal-threshold **diagnostic** classifiers,
not source-exact reconstructed detector policies. It also holds the
model trajectory fixed, unlike an adaptive closed-loop intervention.

The onset-tolerance grid is a **sensitivity analysis**, not several
independent scientific results: an alarm may be a false positive at a
small grace window and a matched detection at a larger grace window.
Report every prespecified tolerance rather than selecting the
most favorable one.

## Calibration versus test-set reporting

On validation traces the operating curve may inform a preregistered
threshold selection protocol. The selected threshold must subsequently
be frozen and independently audited on separate stationary validation
sources before closed-loop training.

On confirmatory test traces this analysis is **descriptive only**.
The tool emits `threshold_selection_allowed=false` and never picks
the best threshold.

This is not a conventional per-observation ROC curve, because the
unit is a change-point event and its causal matching/grace window.
Do not report threshold-sweep AUC as a standard IID classifier ROC AUC.

This module is source-committed and has unit tests, but no actual
research run was conducted while implementing it.
