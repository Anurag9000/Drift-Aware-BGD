# Matched injected-process-variance budgets across VG-BGD gates

Different posterior-gate allocation rules inject different cumulative Q
even when `strength` is identical. The new gate-Q protocol matches the
**amount** of added variance before investigating differences caused by
**where** it is added.

This is a separately identified exploratory study, not a modification to
the frozen original `proposal_selective` equation.

## 1. Source jobs on reserved validation seeds

Start from a complete, previously frozen original-BGD plus CUSUM
configuration with calibration, passive stationary audit and closed-loop
stationary audit already independently passed.

```bash
python -m drift_aware_bgd plan-gate-q \
 --config results/frozen_proposal_reference.json \
 --role gate_budget_fit \
 --methods proposal_global,proposal_gate_power,proposal_gate_inverse,proposal_gate_threshold,proposal_gate_tensorwise \
 --strengths .00025,.0005,.001,.002,.004 \
 --plan-path results/plans/gate_q_fit.jsonl

python -m drift_aware_bgd preflight-plan \
 --plan-path results/plans/gate_q_fit.jsonl --expected-jobs 78
```

The fitting grid uses seeds 9740, 9741, 9742: three frozen selective
reference runs plus 25 candidate gates/strengths per seed, 78 runs.
Every reference/candidate pair has identical model initialization,
stream/transform RNGs, dataset bytes, detector, task-free head,
optimization hyperparameters and evaluation settings. Only the
experimental gate mode and its strength may vary. No experiment runs
while generating a plan.

Run the validation-source jobs using the existing `run-plan` or
`dispatch-parallel` commands. **They have not been executed here.**

## 2. Fit matched-Q strengths

Once the validation source jobs have been independently completed and
validated, provide the three selective reference directories and all
75 candidate directories to `freeze-gate-q` (each repeated
`--reference-run-dir` or `--candidate-run-dir` argument).

```bash
python -m drift_aware_bgd freeze-gate-q \
 --reference-run-dir results/q/fit/reference_seed_9740 \
 --reference-run-dir results/q/fit/reference_seed_9741 \
 --reference-run-dir results/q/fit/reference_seed_9742 \
 --candidate-run-dir results/q/fit/candidate_one \
 --candidate-run-dir results/q/fit/candidate_two \
 --methods proposal_global,proposal_gate_power,proposal_gate_inverse,proposal_gate_threshold,proposal_gate_tensorwise \
 --strengths .00025,.0005,.001,.002,.004 \
 --min-seeds 3 --min-steps 6000 \
 --max-mean-gap .15 --max-worst-gap .30 \
 --output results/calibration/frozen_gate_q.json
```

The candidate paths above are **illustrative placeholders**: the real
command must receive all paths generated in the actual plan, not merely
two candidates.

Per model run, Q is the sum over minibatches of the recorded
`added_variance_mean`: mean added posterior process variance per
parameter per update. For seed s, `gap_s=abs(Q_candidate_s/Q_reference_s-1)`.

For every method and strength, the selector computes the mean and
worst paired relative gap, and chooses the best eligible strength
using a deterministic tie break. **No candidate is accepted** if the
best grid still misses either prespecified matching tolerance. The
frozen result records the complete candidate grid, strength choices,
model/protocol identities, trace hashes, source code fingerprint,
dataset fingerprints and seed provenance.

Zero reference Q is rejected: zero-vs-zero is not meaningful
variance-budget matching.

## 3. Independent audit

```bash
python -m drift_aware_bgd plan-gate-q \
 --config results/frozen_proposal_reference.json \
 --role gate_budget_audit \
 --calibration results/calibration/frozen_gate_q.json \
 --plan-path results/plans/gate_q_audit.jsonl
```

The audit uses independent seeds 9750 and 9751. **Only the strengths
selected in the frozen fitting document** are emitted in the plan.
The planner verifies the frozen source fingerprint and identical
non-seed learning/detector/environment protocol before producing jobs.
For five gate methods this is 2 x (1 reference + 5 selected methods) = 12
jobs rather than the original exhaustive strength sweep. No post-audit
selection or retuning is allowed.

```bash
python -m drift_aware_bgd audit-gate-q \
 --calibration results/calibration/frozen_gate_q.json \
 --reference-run-dir results/q/audit/reference_9750 \
 --reference-run-dir results/q/audit/reference_9751 \
 --candidate-run-dir results/q/audit/selected_candidate_one \
 --candidate-run-dir results/q/audit/selected_candidate_two \
 --min-seeds 2 --min-steps 4000 \
 --output results/calibration/frozen_gate_q_audit.json
```

Candidate path arguments are placeholders; supply every selected
method/seed path. The independent audit recomputes the same Q-gap
metrics on unseen validation seeds. If it misses the frozen
tolerances, it writes a failed audit and exits unsuccessfully. No
positive result can be inferred by dropping a failed condition.

## Scope

Matching Q does not match wall-clock compute, gradient evaluations,
posterior KL, final posterior entropy or the timing of injection.
All these should be reported separately in drift experiments.

This code does not consume hidden task labels for detector decisions,
does not alter the original BGD update and is not evidence of improved
forgetting or generalization. Training and scientific validation on
hardware are still outstanding.

## 4. Frozen matched-Q treatment plan (only after independent audit PASS)

The separate command below is the last link in the experimental pipeline.
It refuses unpassed or modified Q calibration/audit files and generates
only the previously selected gate strengths. The comparison keeps the
*same rate, severity, model, detector and stream protocol* as its
validation Q-budget calibration. New rate/severity conditions require
new independent Q-budget calibrations and audits.

```bash
python -m drift_aware_bgd plan-matched-gate-q \
  --config results/frozen_proposal_reference.json \
  --calibration results/calibration/frozen_gate_q.json \
  --audit results/calibration/frozen_gate_q_audit.json \
  --seeds 901,902 \
  --plan-path results/plans/matched_gate_q_treatments.jsonl

# 2 engineering seeds x (none + original selective + 5 gated controls).
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/matched_gate_q_treatments.jsonl \
  --expected-jobs 14

# The matching dimension deliberately allows different empirically
# calibrated strengths, but never different Q-evidence SHA256 values.
python -m drift_aware_bgd audit-plan \
  --plan-path results/plans/matched_gate_q_treatments.jsonl \
  --method-dimension matched_q --plan-only \
  --required-methods none,proposal_selective,proposal_global,proposal_gate_power,proposal_gate_inverse,proposal_gate_threshold,proposal_gate_tensorwise \
  --expected-jobs 14 --expected-strata 2
```

The actual model training can use the usual `run-plan` or
`dispatch-parallel` execution path. Each resulting job configuration
contains the frozen calibration path/SHA256 and independent audit
path/SHA256. Before training, the BGD runner rereads the proof files,
verifies their hashes, audit success, exact model/detector/environment
identity, reserved seed roles and selected method-specific strength.
This is enforced even when someone bypasses the planner and supplies
a configuration manually.

The standard `comparison_protocol_sha256` continues treating different
diffusion strengths as **incomparable** unless a valid shared matched-Q
audit SHA is present. With such a SHA, strength is the controlled
treatment setting and the audit proof remains an explicit matching key.
This is distinct from the frozen primary 300-job VG-BGD comparison.

Important: matching injected Q in the calibration environment does not
guarantee that Q remains matched on other shift schedules, models,
datasets, detector operating points or posterior states. Do not assert
matched-Q causality outside the audited design.
