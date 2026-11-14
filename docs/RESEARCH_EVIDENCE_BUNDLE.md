# Research publication handoff and evidence bundle

The `bundle-research` command does not train, run new statistical
experiments, modify source results or impute missing jobs. It creates a
new, immutable inventory of all predeclared experimental evidence and
copies only small frozen analysis/calibration artifacts.

## Strict, after verified hardware execution

```bash
python -m drift_aware_bgd bundle-research \
 --root . --plan-path results/plans/proposal.jsonl \
 --output results/publication_bundle
```

This **refuses** bundle creation unless the original source-first
experiment plan is complete (exactly 300 jobs, 75 independent
seed/rate/severity strata, four methods), all source-backed
`validate_run` checks pass, every checkpoint/trace/summary/manifest is
available, the detector calibration/passive/closed-loop/injected-Q
artifacts exist, analysis results are present, and every stage receipt
of the dependency-aware pipeline is still valid at the original
execution device.

It records SHA256 and sizes of all result files including large
checkpoints, but avoids copying many gigabytes of training traces into
the publication folder. Small results, calibration and analysis files
are copied with a second checksum verification. No existing bundle
directory is overwritten.

## Draft handoff for incomplete implementation or results

```bash
python -m drift_aware_bgd bundle-research \
 --root . --plan-path results/plans/proposal.jsonl \
 --output results/draft_research_bundle --draft
```

This is explicitly marked **DRAFT** and lists every missing
prerequisite, absent run artifact and unverified stage. A draft must
never be presented as a completed scientific experiment.

Both modes save `evidence.json`, original artifact SHA256 metadata,
source identity, stage status, comparison methods and a short README.

## Additional mandatory publication checks

Even a successfully frozen evidence bundle does NOT establish novelty
or scientific merit. A responsible research submission still requires
independent paper/source review, effect sizes and seed uncertainty,
method-specific compute accounting, matched baselines, appropriate
multiple-testing correction, qualitative failure analysis, a
reproduction guide and ideally independent code review.

This code is only the evidence-handoff mechanism. In this conversation
the checkout-wide tests, original-author paper parity and GPU
confirmatory training remain unverified.

## Atomic staged publication and local bundle integrity (2026-11-14)

The publisher now creates a private staging directory on the destination filesystem, copies and hashes every included small artifact, and independently rechecks every inventoried source file and the source fingerprint before publishing the final bundle directory. An exception before rename cleans up staging; the final handoff path is not left behind as a misleading half-built publication. A `COMPLETE.json` sentinel records the exact hashes of `evidence.json` and `README.md` and the declared copied paths.

Source evidence may not escape the declared repository root or pass through symlinked files/ancestors. Malformed plans become explicit blockers for draft inventories rather than silently forming purported complete studies. Large raw traces/checkpoints remain external and must be independently validated at their original paths.

The validator checks the completion sentinel, manifest and README hashes, all copied file hashes, and that no unexpected or symlinked files were placed inside the copied-artifacts directory. Run this after a successful bundle export:

```bash
python -m drift_aware_bgd verify-research-bundle --bundle results/draft_research_bundle
```

Successful local bundle verification is **not** equivalent to a complete scientific experiment. The command verifies included handoff files; external checkpoints, the original source data, and planned run correctness still require independent source-first audits.

**Execution evidence:** these safeguards and regression tests are coded and pushed. Full-repository pytest and actual GPU training have not been confirmed in this session. POSIX same-filesystem directory rename publishes staged content atomically when the destination does not exist; like ordinary directory operations, it is not a cryptographic lock against an adversarial concurrent publisher that races to create a new empty destination at exactly the rename instant.
