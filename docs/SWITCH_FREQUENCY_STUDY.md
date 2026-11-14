# RQ1: fixed-horizon switch frequency x drift transition rate

A new exploratory `switch_frequency` study varies how often an
environment switches between domain A and B while preserving the full
training horizon, per-minibatch sample count, source transformations,
nominal shift severity and model/optimizer configuration.

Predeclared factor grid:

- Switch count K: 2, 4, 8, 16.
- Transition duration R (minibatches): 0, 50, 200.
- Two alternating source domains, beginning with domain 0.
- Same total training steps T across the entire grid.
- Each run contains K+1 stable visits and K transition events.
- Total transition steps = K*R; total stable steps = T-K*R.

The study deliberately **does not claim independent stable-dwell
control**. Changing K at a fixed T and R changes the time spent in
stable domains, while changing R at fixed K also changes stable-dwell
time. This is an explicit three-way coupling that must be analyzed
rather than hidden; separate `fixed_hold` and `custom_visits`
studies isolate other relevant quantities.

Example source-plan generation (no GPU training):

```bash
python -m drift_aware_bgd study-plan \
  --study switch_frequency \
  --config configs/reference.json \
  --seeds 901,902 \
  --methods none,constant,uniform,selective \
  --plan-path results/plans/rq1_switch_frequency.jsonl

python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/rq1_switch_frequency.jsonl \
  --expected-jobs 96
```

For the default four exploratory methods and two independent seeds,
the plan has 4 K x 3 R x 4 methods x 2 seeds = 96 jobs.
These jobs are NOT the original frozen 300-job VG-BGD primary matrix.
The environment schedule enforces `K*R+(K+1) <= T`; infeasible
combinations are rejected before creating a plan.

Each training run will record exact transitions, environmental source
counts and evaluator-only sample reuse, while the learner receives
only input images/features and class labels. Recurrence and transition
alarms are then measured by existing source-trace validators.

**Scientific questions:** Does more frequent revisiting improve
retention despite more repeated interference? Does the same rate R
become harder to detect at shorter stable dwell? Are gains caused by
recurrence, time for recovery, or injected process-noise amount?
Analyse effects stratified by K, R, dwell and realized process-Q rather
than collapsing them into a single `rapid` versus `slow` label.

No training was started by implementing this study.
