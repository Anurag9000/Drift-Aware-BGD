# Hierarchical RQ1 drift-rate, severity and method analysis

This is a **supplementary, model-based** analysis of full-factorial
experimental outcomes. It complements the exact seed-paired
permutation/bootstrap inference; it does not replace it.

Install the optional statistical package dependencies:

```bash
python -m pip install -e ".[stats]"
```

Example on completed and independently validated 300-job primary
proposal aggregates:

```bash
python -m drift_aware_bgd analyze-hierarchical \
 --csv results/aggregated/all_validated_runs.csv \
 --methods none,proposal_selective,proposal_global,proposal_constant \
 --metrics prequential_nll,final_mean_accuracy,final_forgetting \
 --rates 0,50,200,800,3200 \
 --severities mild,medium,strong \
 --seeds 41,42,43,44,45 \
 --output results/analysis/hierarchical_rq1.json
```

The new `rate_severity_protocol_sha256` column groups only runs with
the same scientific dataset, model, detector, optimizer settings,
learning budgets, drift-ramp shape and other fixed factors. Its
identity deliberately removes only the *two RQ1 factors*, transition
duration R and shift severity, together with method and RNG seeds.
It does not pool unrelated ablations or different process-noise audit
evidence. Test and validation splits remain separate groups.

The analysis refuses a missing, duplicated, nonfinite or
source-mismatched experimental cell. Every stratum must contain all
predeclared seeds x drift rates x severities x methods. No missing
job can disappear into an incomplete-case regression.

## Statistical model

For outcome y, the default Gaussian maximum-likelihood mixed model is:

```
y ~ C(method) * log(1 + R) * C(severity) + (1 | seed)
```

where `none` is the reference method. The model fits a random
intercept for each independent model/stream seed, with full
method-by-rate-by-severity fixed-effect interactions.
`--no-severity-interactions` gives a simpler two-way
method-by-rate model with severity main effects.

The response is the per-run scientific metric, not each training
minibatch (which would create pseudoreplication). Reported
population-level predictions exclude a particular seed's random
intercept. Every converged fit reports coefficient estimates,
confidence intervals, estimated random-intercept/residual variance
and predicted treatment-minus-plain-BGD differences at each R and
severity. All method and rate terms in the entire predeclared
multi-metric/protocol family are adjusted with Holm FWER and
Benjamini-Hochberg FDR methods.

**Fail-closed behavior:** Singular, nonconverged or nonfinite model
fits are labeled `fit_failed`, with errors and convergence warnings.
The command exits unsuccessfully unless
`--allow-fit-failures` is explicitly chosen for exploratory
debugging, while preserving the diagnostic JSON.

## Interpretation limits

- Five independent seeds are too few for reliably estimating complex
  random effects and high-order interactions in many settings.
- These are Gaussian MixedLM model-based/Wald uncertainty estimates,
  requiring assumptions about residuals, dependence and variance.
- Use exact paired seed-level sign-flip and bootstrap effect estimates
  for complementary assumption-lean evidence.
- No statistical test guarantees publication novelty or meaningful
  practical effect size.
- Prespecify outcomes, rate/severity conditions, contrasts, stopping
  rules and correction family BEFORE any confirmatory test evaluation.
- This module has not been run on a complete GPU-derived primary matrix
  in this conversation.
