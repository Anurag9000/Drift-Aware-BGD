# Evaluator-only exposure and independent metric-integrity contracts

The training system now records *how often the same original training
sample was reused*, separately from the number of times its domain
transformation was seen. This is evaluator provenance, never task ID
or example ID passed to a model or change detector.

## Exposure counters

The stream returns `StreamEnvelope(learner, truth)`. The model and
online detector consume only `learner.inputs` and `learner.labels`.
After the model update, the evaluator-only exposure counter uses
`truth.source_indices` and `truth.source_domains` to maintain:

- Total online example draws.
- Unique original training-pool indices, irrespective of domain.
- Repeated original-example draws.
- Unique *(domain, original index)* pairs.
- Repeated domain-example draws.
- Per-source unique/repeated example draws.
- Continuously transformed samples using source identifier `-1`.

At step t with minibatch size B, let U_t be the number of previously
unseen original sample IDs in that minibatch and P_t the number of
previously unseen source-ID/sample-ID pairs. Exact invariants are

```
new_unique_base_t + repeated_base_t = B
new_unique_source_pair_t + repeated_source_pair_t = B
cumulative_unique_base_t = sum_{i=1..t} new_unique_base_i
cumulative_unique_pair_t = sum_{i=1..t} new_unique_source_pair_i
cumulative_draws_t = t * B
cumulative_unique_pair_t >= cumulative_unique_base_t
```

The counters handle duplicate sample IDs **within** the same batch.
Sampler resets and source recurrences do not reset global counts.

The set-valued state, running counts and stream queues are saved in the
exact BGD checkpoint. Resuming a partial run requires both restored
stream state and restored exposure-counter state to match the same
committed cursor. A corrupted checkpoint is rejected before resuming
training.

The completed `summary.json` contains an
`exposure_accounting` object. The environment-only JSONL trace
contains the per-batch increments and cumulative totals but not a
public list of raw per-example sample IDs.

## Independent validation

`validate_run` independently reconstructs cumulative draw counts,
uniqueness, repeats, per-domain counts, population bounds and summary
fractions from the committed evaluator trace. Missing, inconsistent,
noncontiguous or impossible counts invalidate the completed experiment.

The validator independently recomputes nine families of result
statistics from the committed prequential, environment and evaluation
traces, including detection matching, false alarms, recurrence,
drift-rate tracking, Gaussian population-rate diagnostics (when
applicable), and retention. A mismatch between a reported metric and
the underlying observations is a scientific-integrity failure.

The BGD-specific `audit-variance` command independently verifies
that sum of the logged per-parameter process-Q increments equals
the optimizer's cumulative all-parameter Q. A near-zero total is **not**
allowed to evade this identity through a lax absolute tolerance.

```bash
python -m drift_aware_bgd validate results/completed_run
python -m drift_aware_bgd audit-variance \
  --run-dir results/completed_run \
  --output results/diagnostics/completed_run_q.json
```

## Limitations

A count-based trace audit establishes internal arithmetic consistency.
It does not independently verify every original sample ID or prove
training-data content authenticity. The latter requires signed dataset
bytes/hashes, source code manifests and, for stronger confidence, a
checkpoint replay of the committed evaluator-only sample sequence.

The exact sample-reuse counts are not a measure of data diversity,
semantic novelty or generalization quality. Reusing an index under
several transformations differs from seeing new independent examples.

The source-level tests were committed, but the full checkout test
suite and GPU research experiments remain unverified in this chat.
