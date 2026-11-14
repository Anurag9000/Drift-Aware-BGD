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
