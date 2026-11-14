# RQ3 temporal process-noise ablations: causal timing versus allocation

Original BGD and the frozen proposal's parameterwise selective gate are
unchanged. This exploratory module changes only the **causal scalar
volatility signal** supplied to the existing predictive-prior
process-variance equation:

```text
raw detector volatility: V_t in [0,1]
causal temporal filter:  U_t = T(V_1,...,V_t)
original selective Q:   Q[i,t] = sigma0[i]^2 *
                         min(q_max, strength * U_t * gate_i)
```

The learner never reads a future value or the generating environment's
phase/true change point. A temporal intervention remains a new
scientific method requiring its own frozen calibration, matched-Q
budget checks and independent evaluation. It must not be silently
renamed `proposal_selective` in published comparisons.

## Five timing policies

| `temporal_gate` | Definition |
|---|---|
| `identity` | `U_t=V_t`; original unchanged proposal baseline |
| `ema` | `U_t=decay*U_{t-1}+(1-decay)*V_t`, initialized at zero |
| `delay` | `U_t=V_{t-D}`; first D updates receive zero |
| `hysteresis` | Binary on at `V_t>=on`, off at `V_t<=off` |
| `burst` | A high-threshold rising event activates exactly B updates; rearm after low threshold |

Configuration settings default to an identity temporal filter; every
existing original method therefore uses its original detected Q level
without a new mathematical update rule.

For nonidentity timing, the framework requires original/proposal
selective or global BGD, an enabled causal CUSUM detector and the
ordinary frozen source calibration. The temporally gated strength is
separate from any later matched-Q proof and cannot use hidden schedule
annotations.

## Source-first exploratory plan

On a configuration with independently frozen and audited CUSUM
calibration:

```bash
python -m drift_aware_bgd plan-gate-study \
 --study temporal_gating \
 --config configs/your_frozen_proposal_config.json \
 --seeds 901,902 \
 --plan-path results/plans/temporal_gate_study.jsonl

python -m drift_aware_bgd preflight-plan \
 --plan-path results/plans/temporal_gate_study.jsonl \
 --expected-jobs 30
```

The 30 jobs are three transition durations (0, 200, 800)
times five timing policies times two engineering seeds. Severity,
source architecture, detector calibration and all other model settings
remain fixed.

A research comparison at equal `strength` is *not* necessarily
a comparison at equal injected process variance. Every treatment must
measure and report total Q, time of intervention, alarm/false-alarm
rates, accuracy, forgetting, retention, calibration and computational
cost. For a causal **variance-allocation/timing** conclusion, a
validation-only matched-Q comparison with independently audited
selected strengths is necessary; do not tune on held-out test results.

## Checkpointing, replay and scientific validation

`TemporalVolatilityGate` saves its step counter, EMA, delay queue,
hysteresis state, burst arm, remaining burst duration and last output.
The run checkpoint stores that state atomically alongside model,
optimizer, detector and source stream states, and resume verifies
that its completed step count equals the stream cursor.

Each prequential trace records `temporal_gate_mode`,
`temporal_output_volatility`, original `volatility` and
`applied_volatility`. The completed-run validator independently
replays all temporal inputs and policy states, refusing corrupted
outputs or mismatched final gate state, without using environmental
truth or future minibatches.

Unit tests cover all five exact state machines, invalid inputs,
tampered checkpoints, deterministic resume and trace replay.

## Scientific status

The source code, tests and planner are committed. No complete
checkout tests, GPU training results, independent threshold selection
or matched-Q temporal experimental outcomes are claimed.
