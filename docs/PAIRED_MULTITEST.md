# Design-stratified paired permutation and multiplicity analysis

The `analyze-paired-multitest` command consumes independently validated,
aggregated experiment rows. It does not train or tune models.

```bash
python -m drift_aware_bgd analyze-paired-multitest \
 --csv results/aggregated/all_validated_runs.csv \
 --treatment proposal_selective --control none \
 --metrics prequential_nll,final_mean_accuracy,final_forgetting \
 --permutations 50000 --bootstrap-samples 5000 --seed 17 \
 --output results/analysis/paired_multitest.json
```

## Statistical estimand and unit

Within each exact frozen scientific design, transition rate R and seed,
compare the treatment and control *on the same model initialization and
same dataset/transform streams*. A missing or duplicated treatment/control
cell is a failure by default. Missing cells can be reported with
`--allow-incomplete-pairs`, but such reports are explicitly incomplete and
not suitable as unqualified confirmatory claims.

For seed s let `d_s=metric_treatment_s-metric_control_s`. The effect size
is the arithmetic mean of the seed-paired differences. The interval is
a seed-paired percentile bootstrap CI. The unit of resampling is an
independent seed, never the individual minibatch or evaluation image.

The exact sign-flip statistic is `abs(sum(d_s))`. For n <= 18 pairs, all
2^n independent sign assignments are enumerated, giving an exact
two-sided p-value under a sharp paired sign-exchangeability null. Above
that, the method uses seeded Monte Carlo sign-flips with the conservative
add-one correction.

**A critical five-seed limitation:** with five paired seeds, even if
every paired effect has the same nonzero sign, the minimum exact two-sided
p-value is 2/32 = 0.0625. Therefore a five-seed 300-job matrix cannot
produce an exact two-sided p < 0.05 for a single sign-flip test. Strong
claims should rely on reported effects, uncertainty, independent
replication, larger seed counts, and appropriately predeclared tests.

The method adjusts p-values across the **entire reported family**
of selected metrics and design-rate conditions:

- Benjamini–Hochberg q-values (FDR, with its standard assumptions).
- Holm-adjusted p-values (familywise-error control).

Never cherry-pick metric/condition subsets after inspecting results to
manufacture a smaller adjustment family. Do not pool validation with
confirmatory test results, different datasets, pretrained models,
detector/variance budgets or random-stream identities. The implementation
uses the existing declared design keys from `analysis.py`.

These statistics quantify evidence under their assumptions; they cannot
verify novelty, numerical correctness or publication readiness.
