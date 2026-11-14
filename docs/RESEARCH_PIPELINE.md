# Source-first research pipeline with transitive evidence receipts

The CLI exposes two distinct operations:

```bash
# Read-only. Never starts data download, training or model evaluation.
python -m drift_aware_bgd pipeline-status --root . --device cuda

# Explicitly execute one stage on available hardware.
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage verify
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage calibrate
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage pilot
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage primary
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage diagnose
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage aggregate
python -m drift_aware_bgd pipeline-run --root . --device cuda --stage analyze
```

The stage graph is `verify -> calibrate -> pilot -> primary -> diagnose -> aggregate ->
analyze`. The existing source-first shell script remains the underlying
executor for verification, calibration and training. It is not replaced or
modified by this orchestrator.

Each successful stage receipt is an immutable JSON file in
`results/research_pipeline/receipts/` containing:

- Stage and exact command, device, and explicitly forced LIMIT.
- SHA256 of the current learning source and original source-first shell.
- SHA256 of every immediate parent receipt; validation recursively checks
  every ancestor and its frozen artifacts.
- SHA256 of required output files or deterministic tree digests for
  nonempty output directories, and completion timestamp.

Failures never publish a successful receipt. If a receipt already exists,
its exact contract, all transitive dependencies and output bytes are
independently validated. A stale or corrupt receipt is refused rather than
silently reused.

The **primary** stage forces `LIMIT=0`, not a partial matrix. Before
aggregation and analysis, all 300 expected confirmatory jobs across 75
seed/rate/severity strata and four BGD policies must pass the independent
scientific `validate_run` checks. A missing entire condition or invalid
job cannot be represented as a completed confirmatory study. Pilot only
requires at least one independently validated engineering run.

The pipeline deliberately does **not** support automatically selecting
hyperparameters from confirmatory test data. Stationary calibration,
detector audits, injected-variance budget matching and pilot tuning remain
assigned to the existing validation-only calibration scripts. Their
provenance must be frozen before confirmatory experiments.

## Reliability and limits

- Run from a complete clone of this exact revision with dependencies installed.
- The `--device` choice is part of the stage receipt contract; use it
  consistently across the workflow, or a deliberate new receipt hierarchy.
- Use `--no-reuse` to refuse valid prior receipts instead of silently rerunning
  or overwriting them.
- Changing any source file invalidates previous stage receipts by design,
  including calibration artifacts produced under another revision.
- Stage receipts show successful command exits and artifact hashes. They are
  not cryptographic guarantees against an attacker who can rewrite the entire
  working tree and all receipt files.
- This orchestrator is code, not evidence that the 300 experimental runs,
  numerical reference parity, GPU benchmarks or the publication claims
  have been completed.

## Mandatory diagnostic stage before confirmatory aggregation

The `diagnose` stage runs `diagnose-suite` on all 300 predeclared jobs.
It requires the full 75-stratum, four-method suite to pass independent
scientific validation and checks predictive, detector, diffusion,
posterior and compute stages for each run. It writes
`results/diagnostics/confirmatory_suite.json` with exact plan SHA256,
every valid job, and the count of each diagnostic warning.

**Weak-performing valid jobs are retained.** Unexpected numerical or
artifact integrity errors fail the stage. Warning-level performance
flags are reported, not silently used to select or discard methods.

The aggregate stage now depends on the recorded diagnostic receipt.
The top-level workflow still does not automatically tune hyperparameters
using confirmatory test outcomes.
