# Exact paired sign-flip resolution: critical primary-design feasibility audit

## Main finding (independent of observed results)

The frozen primary proposal matrix is:

- 4 methods (none, proposal_constant, proposal_global, proposal_selective)
- 5 independent seed replicates (41–45)
- 3 severities (mild, medium, strong)
- 5 drift-duration settings (R = 0, 50, 200, 800, 3200)

This is **4 × 5 × 3 × 5 = 300 training jobs**, but only **3 × 5 = 15 unique rate/severity settings**. There are 75 method-complete pairing cells when seed is included (5 × 3 × 5), NOT 75 independent hypotheses. The default control-vs-one-treatment inference uses 2 outcome metrics per setting, hence **15 × 2 = 30 hypotheses** in the Holm/BH family. If the study tests three treatments against control, the declared family would be 15 × 2 × 3 = 90 hypotheses; report this separately, and never select the family size after looking at results.

For a two-sided exact paired sign-flip test with `n` nonzero paired training seeds, the minimum possible p-value is:

```text
p_min = 2 / 2^n = 2^(1-n).
```

The reason is that both the fully matching and fully reversed assignments achieve the same absolute maximum signed-sum statistic, hence at least two of the 2^n equally likely sign assignments are as extreme as the observed data.

With **n=5**, `p_min = 2/32 = 0.0625`. Therefore no effect size, no matter how favorable, can yield `p <= 0.05` using the declared exact two-sided test **even before multiplicity adjustment**. This is a mathematical restriction, NOT a claim about the algorithm's performance.

For a family of `m` hypotheses, Holm's smallest possible first adjusted p-value is at least `min(1, m * p_min)`. At alpha=.05:

| Hypotheses in the family | Mathematical minimum paired seeds for any first Holm rejection |
| --- | ---: |
| 1 | 6 |
| 15 | 10 |
| 30 (default two metrics × 15 settings) | **11** |
| 60 | 12 |
| 90 (three treatments × 30 endpoints/settings) | 12 |
| 150 (not the default protocol) | 13 |

These are **necessary, not sufficient**. Eleven seeds only makes a Holm rejection mathematically possible for the 30-test family. Actual 80%/90% power, effect sizes, noise, publication quality, and biological/engineering relevance require independent pilot evidence or simulation. With n=11 and the same full four-method × three-severity × five-rate matrix, the campaign would require **660 training jobs**, compared with 300 at five seeds.

## Operational commands

Before reserving GPU training time, run a zero-data, zero-training exact resolution audit:

```bash
python -m drift_aware_bgd signflip-resolution \
  --paired-seeds 5 --hypotheses 30 --alpha 0.05
```

To make a resource-allocation script fail fast when Holm significance cannot be attained:

```bash
python -m drift_aware_bgd signflip-resolution \
  --paired-seeds 5 --hypotheses 30 --alpha 0.05 --strict-holm
```

To check the mathematical feasibility of a prospective **re-registered** 11-seed design:

```bash
python -m drift_aware_bgd signflip-resolution \
  --paired-seeds 11 --hypotheses 30 --alpha 0.05 --strict-holm
```

The normal `analyze-paired-multitest` JSON now includes `signflip_resolution_audit` and per-comparison p-value resolution floors. The Monte Carlo sign-flip branch also has a conservative p-value floor `2^(1-n)`, avoiding impossible-looking p-values if a caller forces MC even for small `n`.

## Critical research-protocol boundary

**Do not silently change the frozen 41–45 seed protocol.** Any enlargement from five to eleven seeds must be an explicitly registered design amendment or a separate replication family, decided before observing confirmatory results and without reusing engineering, detector-calibration, or audit seeds. Frozen artifacts and hypotheses must be tracked consistently. Prior claims using five seeds remain descriptive or exploratory for these exact sign-flip tests, regardless of observed p-values.

Do not replace the original science with post-hoc one-sided tests, independently treating repeated drift transitions as extra seeds, or selecting significant rates/metrics after inspecting held-out test results. A prespecified hierarchical/rate-interaction analysis with clearly stated covariance assumptions can complement exact paired sign-flips but should not be advertised as the same randomization-based inference.

## Verification

The exact committed `src/drift_aware_bgd/signflip_resolution.py` blob `1f05c94410e32ba2c20e29118b98578833a922b7` and `tests/test_signflip_resolution.py` blob `849f104bb518a90188d6882412bb9f72acf35cd9` were independently checked via local `git hash-object` and executed in the Python 3.13.5 / pytest 9 CPU environment: **6 passed in 0.03 seconds**.

The new paired inference integration tests are committed but whole-checkout pytest/GPU experiments still have not run successfully. GitHub Actions continues to report failures before usable test steps become available.
