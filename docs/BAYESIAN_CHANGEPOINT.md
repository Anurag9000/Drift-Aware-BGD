# Bayesian run-length passive change-point comparator

A new `bocpd`-named **experimental predictive-reset Bayesian** detector
can replay previously committed, pre-update cross-entropy surprise traces.
The implementation does **not** change the BGD model or optimizer and
never consumes hidden task/domain IDs while making decisions.

It maintains a bounded posterior over run-length hypotheses. Each
hypothesis carries a Normal–Inverse–Gamma posterior over the mean and
variance of Gaussian surprise observations. Its one-step predictive
density is Student-t. At each minibatch, two possible explanations
compete:

- A regime reset with prior probability H, scored under the frozen
  prior predictive distribution.
- Continuation with probability 1-H, scored under each surviving
  run-length posterior predictive distribution.

Posterior probabilities are normalized in log space; at most
`max_hypotheses` branches survive. The reset branch is always retained
and the other branches are pruned by posterior mass.

The reset probability is compared against a threshold to emit an alarm
on an inactive-to-active crossing with an optional cooldown. The
detector is *causal*: it only uses the current already observed
prequential surprise and the previous posterior.

```bash
python -m drift_aware_bgd detectors \
  --run-dir results/validated_source_run --detector bocpd \
  --bocpd-hazard 0.01 --bocpd-threshold 0.5 \
  --bocpd-prior-mean 1.0 --bocpd-prior-beta 1.0 \
  --bocpd-max-hypotheses 256 \
  --output results/passive_bocpd.json
```

**Scientific limitations:** this predictive-reset mixture definition
should not be misrepresented as exact author-source Adams–MacKay
Bayesian Online Change Point Detection parity. It uses a frozen prior
density for the new-regime branch rather than identical conditional
predictives for reset and continuation. It is a distinct, explicit
experimental baseline. The prior, hazard, alarm threshold, maximum
hypotheses and cooldown must be tuned using independent *stationary
validation* traces, then frozen and audited on new stationary sources
before comparison with the proposal detector.

Passive replay holds the trained BGD trajectory fixed. Its alarm
metrics are **not** the performance of a closed-loop BGD model that
actually adapts its posterior in response to this detector. Such
closed-loop experiments require separately implemented and audited
interventions.

No hardware training or publication-result claims are made here.
