# Recovery-time analysis: definitions, censoring and reproduction

## Scientific estimand

For every hidden evaluator-domain transition, the task-free learner receives
only streaming examples and their labels after prediction. The evaluator has
independent, frozen stationary validation targets and scheduled held-out
evaluation snapshots. None of the hidden event metadata is fed into BGD or
the drift detector.

For a transition whose first changed minibatch has zero-based stream position
\`s\`, the first completed affected update is \`s+1\`. The last permitted
evaluation belongs to this event and is at or before the *next* transition
onset. Subsequent learning is **never** used to mark an earlier transition as
recovered.

A reference attainment requires \`consecutive\` scheduled held-out evaluations
meeting \`accuracy >= reference - tolerance\`:

- **First crossing:** first successful evaluation in a qualifying sequence;
  useful retrospectively but not available as a confirmed recovery at the time.
- **Confirmed recovery:** final evaluation in that successful sequence. Only
  this confirmation time is used for the reported Kaplan–Meier recovery curve.
- **Right-censored:** at least one eligible held-out evaluation exists but none
  confirms recovery; censor only at the **last actual evaluation**, not at the
  next transition position.
- **Not observed:** the shift ends before any eligible held-out evaluation.
  Do not count this as a failed adaptation or right-censored event.
- **Already at target:** the destination accuracy reached the target before
  the change, so no new adaptation is required. Report separately; exclude
  from the recovery-at-risk population.
- **Missing target:** no frozen independent reference exists. Never infer a
  target from the confirmatory test trajectory.

Both unobserved and pre-existing-competence frequencies must be considered
alongside the conditional time-to-recovery curve. Otherwise a policy that
remembers a returning domain particularly well could appear to have a smaller
recovery population without that advantage being reflected in the curve.

## Kaplan–Meier and restricted mean

Let \`n_j\` be recovery episodes at risk immediately before measured follow-up
duration \`t_j\`, \`d_j\` the recoveries confirmed at that duration and \`c_j\`
the episodes censored at that duration. The descriptive curve is:

\`\`\`text
S(t) = product over t_j <= t of (1 - d_j/n_j)
risk after t_j = n_j - d_j - c_j
\`\`\`

Confirmed recovery and censoring at the same timestamp share the same
pre-event risk set. Censored cases do not reduce the survival probability,
only subsequent risk-set size. Time is measured in completed minibatch
updates from the first shifted update.

If the user specifies a common \`--tau\`, the restricted mean unconfirmed
duration is \`integral_0^tau S(t) dt\`. A horizon beyond the last observed event is identifiable only if the
at-risk Kaplan–Meier survival probability has reached zero through confirmed
recoveries. Unresolved positive survival after the last censored observation
must not be extrapolated. Use a predeclared \`tau\` supported by
each compared method; do not cherry-pick a favorable horizon.

**Limitations:** events within one continual-learning model and repeated
domains are dependent, informative censoring is possible, and the pooled
Kaplan–Meier curve is descriptive. Do not use ordinary independent-event
standard errors or claim significance from the pooled curve. Confirmatory
inference needs seed/trajectory-clustered paired resampling, protocol-frozen
endpoints and sensitivity analysis of censoring assumptions.

## Commands

After executing and validating the declared research jobs, aggregate them:

\`\`\`bash
python -m drift_aware_bgd aggregate \
  --plan-path results/plans/proposal.jsonl \
  --output results/aggregated
\`\`\`

Outputs include \`all_validated_runs.csv\`, \`adaptation_events.csv\` and
\`audit.json\`. The event file records per-transition status, onset,
reference target, first crossing, confirmation delay, measured follow-up and
all exact experiment identity keys.

For an explicitly matched seed-level descriptive report:

\`\`\`bash
python -m drift_aware_bgd analyze-adaptation \
  --csv results/aggregated/adaptation_events.csv \
  --output results/analysis/adaptation_survival.json
\`\`\`

Optionally provide a predeclared \`--tau 100\` (completed minibatch updates).
The command refuses failed planned runs or incomplete seed sets by default.
\`--allow-incomplete\` is a conspicuous **exploratory** override and never
converts incomplete results into confirmatory scientific evidence.

Stationary zero-transition controls are recognized by their explicit zero
event count and do not falsely count as missing recovery results. A run with
actual transitions but missing event rows fails the audit.

## Verification evidence

The exact committed \`adaptation_survival.py\` blob
\`6e7a48549612e30ed5c1108255b1000758d2f0c2\` and
\`adaptation_event_analysis.py\` blob
\`868b4d40536cf04003c62fc7c2b1f0a5d07c9f57\`
were reproduced byte-for-byte in a local Python 3.13 environment.
\`git hash-object\` matched both GitHub content blobs and the isolated
pytest cases completed **15 passed**. These tests cover pure KM/RMST
arithmetic, censored and pre-existing outcomes, invalid durations, complete
seed matching, dataset identity, schedule identity, missing results, and
stationary no-change controls.

The *integrated* \`training.py\`, \`experiments.py\`, complete repository pytest
suite, dataset pipeline, CUDA training, and science experiments are **not**
verified by this isolated pass. GitHub-hosted Actions jobs are still failing
without executed-test steps being available through the connection. No
numerical model improvement or publication claim follows from these tests.

Additional fail-closed validation rejects any event marked `missing_target`; an
experiment with partial stationary targets cannot be used to claim a
confirmatory adaptation-survival comparison. The isolated test harness
passed the additional targeted case, and the active Git blob SHA was
confirmed against the exact local source.

## Whole-seed paired uncertainty for recovery time (2026-11-14)

The standalone `adaptation_cluster_bootstrap.py` and `analyze-adaptation` support seed-clustered uncertainty. The unit of resampling is the **complete independent training seed**, including every transition in that seed's trajectory. Treatment and control use the **same sampled seeds in every bootstrap replicate**, retaining paired experimental conditions and within-learner dependence.

Set `--paired-control`, `--paired-treatment`, and a **prespecified positive** `--tau` in completed minibatch updates. Each seed in both methods must include at least one measured recovery/censoring episode and must identify survival through `tau`: either measured follow-up extends to that horizon, or all remaining risk has already resolved through confirmed recoveries. Positive unresolved survival after censoring is never extrapolated. Missing seeds, truncated event rows, duplicate run identities, and `--allow-incomplete` are rejected for paired recovery uncertainty.

```bash
python -m drift_aware_bgd analyze-adaptation \
  --csv results/aggregated/adaptation_events.csv \
  --output results/analysis/paired_recovery.json \
  --paired-control none --paired-treatment proposal_selective \
  --tau 100 --bootstrap-samples 2000 --bootstrap-seed 17
```

Output includes the treatment-minus-control contrast and 95% **seed-cluster percentile** bootstrap intervals for conditional restricted mean unconfirmed update time; fractions already competent before a change; unobserved short transitions; confirmed recoveries across all shifts; and eligibility for the censoring-risk set. The pre-existing and unobserved fractions remain separate from conditional recovery-time endpoints.

**Statistical limitations:** A 5-seed interval can be highly unstable; informative censoring is not removed by clustering; KM assumes noninformative censoring conditional on design; no adjustment for multiple hypotheses or post-selection is supplied. All bootstrap contrasts are explicitly labeled exploratory and must not be interpreted as publication-ready confirmatory significance claims without a frozen protocol and suitable sensitivity analyses.

**Implementation status:** The core module, event-row completeness audit, CLI, and regression tests are pushed to main. Full checkout pytest and GPU scientific execution have not yet been verified.

### Verified identifiable-tail correction (2026-11-14)

When the KM survival curve reaches exactly zero, subsequent restricted-mean contribution is zero and a later prespecified horizon is mathematically identifiable. If survival remains positive after the last censored follow-up, its tail is unidentified and extending it is forbidden. The survival and seed-bootstrap kernels enforce this distinction. The exact Git-blob-matched local focused test suite passed 20 tests in 0.11 seconds, including four targeted tail-identifiability cases.
