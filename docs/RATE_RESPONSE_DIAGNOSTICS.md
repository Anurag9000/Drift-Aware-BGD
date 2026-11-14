# Rate-of-change diagnostics: rare events, response timing and nonleakage

## Problem

Raw Pearson/Spearman correlations between the detector's estimated change
rate and an oracle trajectory can hide weak detection quality when the stream
contains long stationary periods. Correlation also fails to distinguish a
correctly located change response from one delayed by several optimizer steps.

This module is **evaluator-only**: it reads saved prequential signals and
hidden environment truth after the learner has finished. Neither truth nor
the best lag is passed into training, calibration, threshold selection,
diffusion policies or the model.

## Mathematical definitions

At optimizer update t, let

- r_t >= 0 denote the designed rate of change;
- s_t >= 0 denote the causal detector's prequential rate proxy;
- epsilon >= 0 denote a declared small-positive threshold.

Define z_t = 1[r_t > epsilon]. The **positive-change prevalence** is
sum(z_t)/T. This matters because a detector can look impressive under
ordinary global correlations while failing to prioritize the few updates
with actual change.

**Average precision (AP)** is computed by sorting s_t from largest to
smallest. Scores tied exactly are processed together; the precision at
the end of each tied group is multiplied by the fraction of new positives
in that group. A fully tied signal has AP equal to positive-change
prevalence. The prevalence is reported as a random-ranking reference,
not a formal detector significance test.

For each declared signed lag L in [-max_lag,+max_lag], the evaluator
computes Pearson correlation between r_t and s_(t+L) over the valid
overlap. A positive L means the detector responds **after** the change;
a negative L means its signal precedes the designed change. Either
relationship can be affected by the ramp schedule, autocorrelation and
data leakage. The highest-in-grid lag is therefore clearly labeled
**exploratory**, not an estimated causal detection delay or a threshold
selected for a final confirmatory model.

Transition-only correlation is computed using updates with r_t>epsilon,
separately from the whole-stream correlation. If too few positive
observations exist or one signal is constant, it is undefined (null),
not zero.

For a wholly stationary stream: AP and truth-signal correlation are
undefined. The evaluator still reports the mean rate proxy over stable
updates, which is important for false-plasticity investigations.

## Physical interpretation of truth

Ordinary source-mixture streams measure

    0.5 * sum_d |P_t(D=d)-P_(t-1)(D=d)|

where D is a **latent generating-domain ID**. This is not necessarily
total variation over visible images. Signed lag and AP refer only to
this explicitly named rate measure.

For the analytic Gaussian benchmark, a second evaluation is computed
using exact population joint total variation of (X,Y) when the mixture
has a supported two-domain representation. The separate
\`gaussian_population_joint_tv_rate\` trace must **not** be conflated
with latent source-ID total variation or with marginal image TV P(X).

## Artifacts

Each completed run stores:

- \`latent_rate_diagnostics\`: signed lag curve, rare-change AP and prevalence;
- \`gaussian_population_rate_diagnostics\`: the separate analytic population
  measure, or an explicit unavailable/not-applicable status.

The scientific validator independently recomputes these from the
saved prequential and environment traces. Aggregation and analysis
expose method-by-rate comparisons of AP and positive-only rate
correlation, while marking post-selected best lag descriptive only.
The stagewise diagnostic report includes a rate-tracking stage and
may flag AP that fails to improve on prevalence, or a suspicious
negative-lag peak. Such findings are *research diagnostics*, not
automatic triggers to change hyperparameters or exclude evidence.

## Reproduction and experimental safeguards

After installing the repository in a GPU-independent environment:

\`\`\`bash
python -m pytest -q tests/test_drift_rate_diagnostics.py
python -m pytest -q tests/test_drift_rate_e2e.py
python -m pytest -q tests/test_stagewise_diagnostics.py
\`\`\`

For frozen experimental results, use the independently validated
aggregation and analysis pipeline. Never optimize the detector's
filter or threshold against the final held-out test-set rate
statistics. Use disjoint engineering/validation seeds and predeclare
AP, lag grid and temporal windows before confirmatory testing.

## Limitations

- AP evaluates *ranking* of minibatches with change; it is not
  calibrated event-level precision/recall or the fraction of domains
  correctly identified.
- A signed-lag peak is a post-selected time-series statistic. Slow
  changes, periodic schedules and strongly autocorrelated rate
  signals can distort it.
- Using batches with r_t>epsilon changes the statistical population.
  The positive-only correlation can be undefined even when the
  whole-stream correlation is large.
- Source-label TV and Gaussian joint-TV use different physical
  measures. Their raw magnitudes must not be pooled in one regression.
- No real-data method advantage is established until independent
  multi-seed, held-out runs are completed.

**Verification state:** Source and regression tests are committed,
but a complete checkout pytest/GPU run has not yet passed in the
connected environment. Do not report unexecuted tests as passing.
