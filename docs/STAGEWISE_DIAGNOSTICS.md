# Stage-by-stage post-run diagnostics

`diagnose-run` is a **read-only analysis of a completed run** (apart from
writing its diagnostic JSON). It never trains, selects an algorithm,
changes hyperparameters, or implicitly restarts a failed job.

```bash
python -m drift_aware_bgd diagnose-run \
 --run-dir results/example_completed_run \
 --output results/diagnostics/example.json
```

The first stage calls the repository's independent `validate_run`. If
the artifact fails scientific integrity, further interpretation is
refused, instead of inventing metrics from a partial trace.

For valid runs, the report contains these ordered stages:

1. Artifact integrity and trace provenance
2. Exact scheduled example exposure and source-truth units
3. Prequential accuracy/NLL trajectory, first versus second half
4. Detector alarms and stationary false-change warnings
5. Injected process-noise mean, maximum and proposal upper bound
6. Posterior std numerical health and contraction warning
7. Final evaluator accuracy, forgetting, ECE and Brier
8. Recorded forwards, time and peak CUDA allocation

Diagnostic flags have separate **warning** or **error** severity.
Integrity errors block aggregation readiness. Warnings flag
potential scientific bottlenecks without claiming broken source code.

Optionally supply a **prespecified** JSON acceptance policy:

```json
{
  "min_final_seen_accuracy": 0.7,
  "max_mean_final_forgetting": 0.2,
  "max_prequential_nll": 1.0,
  "max_false_alarms_per_1000": 1.0,
  "max_final_mean_ece": 0.15
}
```

```bash
python -m drift_aware_bgd diagnose-run \
 --run-dir results/example_completed_run \
 --targets results/acceptance_targets_frozen.json \
 --output results/diagnostics/with_acceptance.json
```

Targets must be selected *before* confirming on held-out test evidence.
A target threshold violation is a scientific performance flag, not an
automatic code repair; iterative changes must use engineering/validation
seeds, followed by independent new confirmatory tests.

This is diagnostic infrastructure, not evidence that the
research algorithms perform well. Numeric thresholds in the example are
illustrative, not universally valid accuracy or false-alarm standards.
