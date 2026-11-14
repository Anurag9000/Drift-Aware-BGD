# Stationary-noise negative control for drift detectors

A detector may confuse random hard examples, noisy observations or stochastic
gradient fluctuations with an actual change in P(x,y). The
`scenario=stationary_noise` environment adds fresh iid zero-mean Gaussian
observation noise at a constant standard deviation while keeping the
generating domain, labels, source-prior and preprocessing unchanged.

The noise generator is independent of all training, model, transformation and
MC prediction RNGs. Its state is checkpointed and restored to reproduce
exactly the same noisy minibatches after an interrupted run.

All nominal source-domain drift rates are identically zero, and no task
ID or other environment metadata enters the learner. Test observations
are not sampled from the training data; ordinary held-out sets remain
evaluator-owned and uncorrupted unless separately configured.

```bash
python -m drift_aware_bgd study-plan --study stationary_noise \
  --config configs/reference.json --seeds 901,902 \
  --plan-path results/plans/stationary_noise.jsonl

python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/stationary_noise.jsonl --expected-jobs 24
```

The exploratory planner crosses three fixed observation-noise levels
(0.05, 0.10, 0.20) with four existing BGD adaptation policies and the
requested seeds. Results from this control must be reported separately
from true source-distribution transitions.

**Interpretation:** this is a *no distribution change over time*
control, not a claim that noisy and clean datasets have identical
observation distributions. Stationary noise is present at the same
strength from the start to the end of each noisy run. A detector firing
under this condition is a candidate false environmental-change alarm;
evaluate against matched noise-free and chunk-reset controls as well.

No actual hardware experiments have been executed as part of introducing
this code.
