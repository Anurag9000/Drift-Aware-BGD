# Focused single-seed campaign

Supersedes 1,094-job ledger at 379dd0ff2467ad55f675ceb1aa00553cbbb334eb; old rows remain in Git history, not executable. Exactly one replication per condition; independent calibration/development/audit/evaluation roles. 413 jobs, 8775080 updates, 86926800 sampled backwards excluding VBS. No automatic expansion.

| Block | Jobs |
|---|---:|
| C00 | 3 |
| C01 | 5 |
| C02 | 9 |
| C03 | 30 |
| C04 | 16 |
| C05 | 26 |
| C06 | 18 |
| C07 | 25 |
| C08 | 2 |
| C09 | 6 |
| C10 | 5 |
| C11 | 4 |
| C12 | 20 |
| C14 | 15 |
| C15 | 60 |
| C16 | 26 |
| C17 | 3 |
| C18 | 18 |
| C19 | 14 |
| C20 | 5 |
| C21 | 6 |
| C22 | 2 |
| C23 | 6 |
| C24 | 7 |
| C25 | 24 |
| C26 | 13 |
| C27 | 36 |
| C28 | 9 |
| **Total** | **413** |

| Priority | Jobs | Positions |
|---|---:|---|
| 1: Core viability | 53 | 1–53 |
| 2: Mechanisms and domain scaling | 86 | 54–139 |
| 3: Cross-benchmark generalization | 135 | 140–274 |
| 4: Focused dose and compute controls | 43 | 275–317 |
| 5: Held-out preparation and CIFAR pilot | 36 | 318–353 |
| 6: Frozen held-out assessment | 60 | 354–413 |

## Design

- **calibration:** One independent run per normalizer, threshold and passive audit role per group; no across-seed claims.
- **constant:** C01 fits corrected dose for core strong streams; C14 independently fits corrected dose per held-out severity and duration.
- **budget:** Defaults alpha .001, max fractional per-step precision loss .02 and lifetime absolute variance equal to total initial variance, as exploratory predeclared choices, not optimal.
- **domain_count:** 2/3/4/5 at R0/R800; 10/20 at R800; fixed-horizon stable/corrected comparison for 2/3/4 and larger counts at R800.
- **gates:** Fail closed on missing calibration; active failures recorded; no silent retuning, no scientific failure retries.
- **cross_benchmark:** One seed per configuration with independently reserved calibration/development/evaluation roles. Harmonized 20000-update cross-benchmark comparisons; previous stable/corrected rows incorrectly mixed 8000 and 20000 updates. Small-model comparison uses 6000 updates so R800 has a stable hold. All Gaussian extensions and references use the same independent diagonal BGD backend as Gaussian calibration; not a claim of original-source parity.
- **sensitivity:** B16/B32 exposure-matched and K5 vs K10 at representative rate; separate calibration. Fixed-backward grid removed because exposure confounded.
- **passive_baselines:** Independent threshold-fit and stationary audit of Page-Hinkley, River ADWIN and Bayesian predictive reset on already planned traces; no extra training. Failed audit or missing dependency is recorded.
- **heldout:** 60 single-seed test jobs: original BGD, stable BGD, corrected VG-BGD and independent average-dose constant control, five domains, 20000 updates, all 15 severity/duration cells. Corrected/stable/constant share optimizer. Disjoint permuted calibration and corrected closed-loop audit. No confirmatory claim.
- **ramp:** Power ramps use the proposal's p=4; linear, cosine and power comparisons preserve symmetric exposure.
- **focused:** All major factors retained, not all interactions. Independent adaptation targets limited to nine exact protocols; other targets unavailable. Historical reuse not counted until attested.
- **matched_q:** Corrected selective reference; corrected global and global burst, two rates, three strengths, independent audit, 15% empirical tolerance; not exact equality.

## Run

```bash
bash scripts/run_drift_followup.sh --device cuda --data-root /path/to/data --include-heldout
```

Without flag excludes 60 heldout rows. Inspect `python scripts/run_drift_followup.py --list-order`; optional `--through-tier` and `--through-order`. Default output `results/followup_20261201_focused`. Historical results untouched. No GPU execution or full test success claimed. Prior CI failed during dependency install (disk space); verify before training.

## Limitations
- Faithful MESU / exact Li et al. implementation and verification are not available in this runner; neural VBS is an explicitly experimental comparator, not a source-author reproduction.
- Historical auxiliary checkpoint probes, exact historical host/profile and archive reconciliation require original artifacts and host access; no fake training rows.
- Original confirmatory inference, multi-seed calibration confidence, and publication-level statistics cannot be satisfied with one seed. Original frozen confirmatory protocol is unchanged.
- CIFAR competence and matched-Q are conditional; failures block dependent runs; no silent retuning.
- Exact equal-wallclock matching and active closed-loop variants of external alarm detectors remain unimplemented; passive detector comparisons are integrated.
- Broad CIFAR corruption grid, extreme MC/batch and fixed-backward sweeps, additional matched-Q variants, full secondary reference matrix and active label-corruption interventions excluded from focused campaign. Label-corruption diagnostic remains passive. No claims for omitted interactions.

Four C25 main control trajectories are reused from identical C05 configurations. The report links them explicitly and evaluates realized main-stream dosage mismatch rather than asserting exact equality.
