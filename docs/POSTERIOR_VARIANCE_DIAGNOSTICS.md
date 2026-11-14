# BGD uncertainty, effective-plasticity and injected-Q auditing

The source-backed diagonal BGD optimizer update is unchanged. Its posterior
summary now records additional scientifically interpretable quantities.

Given model parameter i with posterior standard deviation sigma_i,
initial variance sigma0_i^2, and original BGD mean-step scalar eta:

- Mean variance: mean_i(sigma_i^2).
- **Normalized plasticity**: r_i=sigma_i^2/sigma0_i^2.
- Effective mean-update coefficient:
  alpha_i=eta*sigma_i^2, because original BGD updates
  mu_i <- mu_i - eta*sigma_i^2*g_i.
- Fraction of parameters contracted below 10% of initial variance.
- Gaussian posterior differential entropy per parameter:
  (1/2)*log(2*pi*e*sigma_i^2).
- RMS of the last completed BGD gradient over all parameters.
- Per-parameter-tensor mean uncertainty/plasticity statistics.

These diagnostics are collected at the existing posterior snapshot cadence
and at the final run summary. They require no extra training or additional
learning inputs. They are **not** optimizer changes.

## Independent injected-Q accounting

```bash
python -m drift_aware_bgd audit-variance \
 --run-dir results/completed_bgd_run \
 --relative-tolerance 1e-5 \
 --output results/diagnostics/completed_bgd_variance.json
```

Let Q[i,t] be variance added to parameter i on online update t. The
training trace records qbar_t=mean_i(Q[i,t]) as
`added_variance_mean`. The optimizer independently accumulates
`cumulative_diffusion=sum_{i,t}(Q[i,t])`. Therefore:

`sum_t(qbar_t)*number_of_parameters == cumulative_diffusion`.

The audit independently checks this identity, per-step integrity and
nonnegative Q, along with zero-Q for a diffusion-none baseline.
It also reports:

- Cumulative Q per parameter and all-parameter total.
- Q by evaluator-only environmental phase (hold versus transition).
- Share of online updates receiving positive injected variance.
- Maximum Q, average cap fraction and volatility-to-Q correlation.
- Descriptive correlation between Q and evaluator-only true drift rate.

The generating environment's phase and true drift rate are read **only
after** training from a separate committed evaluator trace; they are
never fed to the online detector or optimizer.

If the independent Q sum disagrees with the optimizer state, the
audit exits unsuccessfully. Matched-Q calibration requires this identity
on every candidate and reference source before doing hyperparameter
selection. The stagewise diagnostic report also flags it as an
integrity error.

## Aggregation and statistics

The full aggregate adds final variance, normalized plasticity,
effective mean-step coefficient, fraction strongly contracted,
Gaussian entropy and gradient RMS as named columns. These can be
analyzed with the existing seed-matched analysis routines, while
respecting dataset, detector, source, treatment and evaluation-split
identities.

Caveat: entropy here refers to the diagonal Gaussian parameter
posterior, not predictive entropy over output classes. Effective
mean-update coefficients are BGD-native and should not be directly
interpreted as equivalent SGD/Adam learning rates.

No actual GPU results were computed while adding these measurements.
