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


## Correcting multiplicity across all treatments

The `analyze-paired-multitest` CLI now supports the full predeclared treatment
family through `--treatments` (comma-separated). It runs each seed-paired
control comparison but **recomputes Holm and BH corrections over the combined
treatment × metric × rate × severity family**, not separately for each arm.

For the full proposal matrix (three treatments vs the same `none` control),
there are **3 × 2 × 3 × 5 = 90 hypotheses**, so the exact Holm feasibility
limit becomes **12 seeds**. That would mean **4 × 12 × 3 × 5 = 720 training
jobs** in a newly preregistered complete four-method campaign.

```bash
python -m drift_aware_bgd signflip-resolution \
  --paired-seeds 5 --hypotheses 90 --alpha .05 --strict-holm

python -m drift_aware_bgd analyze-paired-multitest \
  --csv results/aggregated/all_validated_runs.csv \
  --output results/analysis/combined_treatments.json \
  --control none \
  --treatments proposal_constant,proposal_global,proposal_selective \
  --metrics prequential_nll,final_mean_accuracy
```

The second command produces an **exploratory** family unless the immutable
complete-plan evidence gate is explicitly supplied. For final confirmatory
reporting, provide `--confirmatory-plan`, `--expected-jobs`,
`--expected-strata`, and `--required-methods` consistently. An explicit
multi-treatment confirmatory family cannot omit a method declared in
`--required-methods`.

The source-first `primary` script runs the zero-data sign-flip preflight
before any heavy work. Its default `RESOLUTION_HYPOTHESES=30` represents the
prespecified single primary treatment-vs-control pair. If the registered
hypotheses include **all three treatments**, run it with
`RESOLUTION_HYPOTHESES=90`. `STRICT_HOLM_FEASIBILITY=1` optionally aborts
a scientifically impossible exact-test design before launching any GPU jobs.
Nothing here automatically changes the frozen five-seed schedule.

**Implementation evidence boundary:** The exact standalone resolution module
has six locally executed passing tests. Integrated multi-treatment regression
tests are authored and committed, but the whole checkout and GPU studies
remain unverified.

## Automatic plan-derived hypothesis audit (2026-11-14)

The earlier `signflip-resolution` command requires manual inputs for seed
count and hypothesis count. The complementary `signflip-plan-preflight`
command reads the **actual frozen planned job configurations**, reconstructs
every non-treatment scientific condition and its independent seed set, and
computes the exact hypothesis family:

```text
m = (# distinct normalized environment conditions, including R)
    × (# declared treatments versus control)
    × (# predeclared outcome metrics)
```

It does **not** mistake multiple training seeds or the four method jobs for
independent hypotheses. It refuses an absent required treatment in any
condition-seed cell, duplicated job/output identities, different training
or transformation RNG streams within a matched comparison, and mismatched
seed sets across conditions by default.

For the **original** frozen five-seed 300-job plan with all three proposal
treatments and two primary endpoints, run:

```bash
python -m drift_aware_bgd signflip-plan-preflight \
  --plan-path results/plans/proposal.jsonl \
  --control none \
  --treatments proposal_constant,proposal_global,proposal_selective \
  --metrics prequential_nll,final_mean_accuracy \
  --expected-jobs 300 --expected-conditions 15
```

The expected result is 90 hypotheses across 15 conditions, five seed pairs
per condition, and a warning that Holm significance is not mathematically
attainable. `--strict-holm` turns that warning into a nonzero exit so
expensive GPU launches can be blocked intentionally.

The matching key includes the normalized non-treatment optimizer, model,
stream and detector configuration plus transition duration. A mismatch
across candidate methods is rejected rather than making an unjustified
paired comparison.

**Important limitation:** even this automatic audit cannot detect an
entire condition missing from *both* the plan and the input data without
the **independently declared** `--expected-conditions` and
`--expected-jobs`. Do not derive those expected values from an
incomplete plan. This is a no-data mathematical feasibility check, **not
a training result, statistical power calculation, or verification of
source artifacts**.

The original five-seed protocol remains frozen. A scientifically
pre-registered 12-seed, 90-hypothesis four-method replication would have
720 jobs. An expanded study needs a separate approved seed policy;
merely adding seeds 46–52 to `proposal` will be rejected by the existing
frozen confirmatory seed-role guard.

## Monte Carlo iteration resolution is a separate necessary constraint (2026-11-14)

The exact two-sided sign-flip test enumerates all assignments up to
`exact_max_n=18` seed pairs. Above that it uses `iterations` randomly
drawn sign-flips, with an add-one p-value estimator and the conservative
exact sign-flip minimum:

```text
p_MC = max((extreme+1)/(iterations+1), 2^(1-n))
minimum attainable MC p = max(1/(iterations+1), 2^(1-n))
```

This distinction matters when a future study expands beyond 18 seeds:
even when the exact-test mathematical bound says a Holm rejection is
possible, insufficient Monte Carlo iterations can make the implemented
estimator incapable of reporting a sufficiently small p-value.

For a family of `m` hypotheses, a **necessary** first Holm rejection
condition for MC mode is

```text
m × max(1/(iterations+1), 2^(1-n)) <= alpha.
```

For example, with 20 seeds, 90 hypotheses and 100 MC draws:
the exact minimum is about 0.0000019, but the minimum reported Monte
Carlo p-value is 1/101 ≈ 0.0099. A first Holm rejection at alpha=.05
is then impossible. At least 1,799 Monte Carlo iterations are needed
to pass the *numerical-resolution* threshold for m=90 at alpha=.05;
this is not a guarantee of significance, acceptable Monte Carlo
precision, or adequate statistical power. The normal 50,000-draw
default exceeds this resolution minimum.

Both `signflip-resolution` and `signflip-plan-preflight` accept
`--iterations` and `--exact-max-n`; their `--strict-holm` flags
now reject based on **the implemented estimator's** reachability
rather than the theoretical exact-test bound alone. The paired
statistical reports retain both floors separately, preventing a
Monte Carlo p-value limitation from being mistaken for a lack of
scientific effect.

```bash
python -m drift_aware_bgd signflip-resolution \
  --paired-seeds 20 --hypotheses 90 --iterations 100 \
  --exact-max-n 18 --strict-holm
```

This preflight must refuse that configuration without running the
learner. It is a test-design safety check, not an experimental result.
