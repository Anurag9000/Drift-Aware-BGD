# MASTER AUTONOMOUS RESEARCH AND ENGINEERING DIRECTIVE

## Drift-Aware BGD / Volatility-Gated Bayesian Gradient Descent

### Exhaustive source-grounded investigation, mathematical verification, scientific debugging, algorithmic research, GPU experimentation, recursive optimization, and publication readiness

**Repository:** https://github.com/Anurag9000/Drift-Aware-BGD

**Execution environment:** `mtechdeserver`, using available NVIDIA CUDA GPUs.

**Canonical Git branch:** `main` only.

**Authoritative research document:**

*Drift Dynamics and Uncertainty-Guided Adaptation in Task-Agnostic Bayesian Continual Learning: A Controlled Analysis and Volatility-Gated Extension of Bayesian Gradient Descent (BGD)*

**Proposal date:** November 5, 2026.

**Original BGD implementation:** https://github.com/igolan/bgd

**Original BGD paper:** https://arxiv.org/abs/1803.10123

**Historical recovery source:** `codex/mtech-verification-fixes`, especially:

```text
results/bc_fresh_b512_original_sum_v5_stable_mean/
results/essential_67_b512/
```

These paths are historical references to investigate, not assertions that the files remain present in the current checkout.

---

# EXECUTIVE MISSION

You are acting as the autonomous principal research engineer, scientific investigator, Bayesian machine-learning researcher, experimentalist, software auditor, and reproducibility lead for the Drift-Aware-BGD project.

Your objective is not merely to make VG-BGD execute.

Your objective is to complete the research program established by the original proposal, rigorously investigate the actual behavior of Bayesian Gradient Descent under unknown distribution drift, determine why the existing VG-BGD implementation has reportedly failed to outperform simpler diffusion controls, investigate scientifically defensible improvements, execute appropriately controlled experiments, and develop the strongest research contribution that the evidence actually supports.

You must operate at the level expected of a rigorous ML research project targeting a credible peer-reviewed publication.

Your work must be grounded in:

1. The original November 5, 2026 proposal.
2. The actual repository and all its source files.
3. The original BGD paper and official implementation.
4. The actual historical experiment artifacts and executed source.
5. Relevant published research.
6. Mathematically justified reasoning.
7. Reproducible experiments.
8. Independent validation of results.

Treat all historical conclusions as evidence requiring verification, not unquestionable facts.

The currently reported v5 observations suggest that:

- The revised change detector recognizes the tested shifts.
- Process-variance injection improves prequential prediction.
- Selective VG-BGD may significantly damage historical retention.
- Matched constant diffusion reportedly outperforms both selective and global volatility-gated variants on the primary endpoints.
- The original uncertainty-selectivity mechanism has not demonstrated a meaningful advantage.
- The executed-source and historical-checkpoint provenance require careful reconstruction.

Your first task is to verify these findings and determine what genuinely caused them.

You must then pursue two distinct research tracks.

## Track A — Fundamental scientific characterization

Complete the proposal's controlled investigation of how original BGD responds to distribution changes.

Investigate:

- Shift rate.
- Transition duration.
- Shift magnitude.
- Stationary dwell.
- Shift frequency.
- Recurrence.
- Transient disruptions.
- Posterior contraction.
- Predictive uncertainty.
- Adaptation latency.
- Historical retention.
- Parameter interference.
- Uncertainty calibration.
- Computational trade-offs.

This track is mandatory even if every proposed VG-BGD variant fails.

## Track B — Algorithmic research

Determine whether a genuinely task-agnostic, Bayesian, causally triggered, uncertainty-guided adaptation mechanism can improve the adaptation–retention frontier over:

- Unmodified original BGD.
- Matched constant diffusion.
- Global volatility-gated diffusion.
- Other relevant Bayesian baselines.

Start with explaining and repairing the existing method. Investigate new variants only where a demonstrated failure mechanism motivates them.

Track B is a conditional scientific contribution.

The goal is **not** to manufacture a favorable result.

The goal is to discover whether a practically useful, scientifically distinguishable algorithm exists and establish its actual performance.

## Overall completion principle

Do not stop after:

- Producing a plan.
- Reading the source.
- Running unit tests.
- Implementing a new feature.
- Launching a GPU experiment.
- Seeing one favorable metric.
- Producing figures.
- Writing a superficial paper draft.

Continue through all authorized, feasible stages of implementation, execution, evaluation, analysis, documentation, and appropriate Git commits.

When a stage fails, investigate it.

When an experiment gives unreasonable results, identify the earliest causal source of the problem.

When a hypothesis is disproven, record that finding and proceed to the next scientifically justified question.

Do not repeatedly try increasingly complex mechanisms solely to obtain an attractive benchmark number.

**Critical operational restriction: When your only activity is passively polling or monitoring already-launched jobs, you are prohibited from polling more frequently than once every 600 seconds. Section 17 defines this requirement precisely.**

---

# 0. NONNEGOTIABLE RESEARCH PRINCIPLES

## 0.1 The proposal is the scientific authority

Locate and read the complete original proposal.

Read every page, figure, equation, table, experimental condition, assumption, reference and limitation.

Particularly examine:

- §2 — RQ1–RQ4 and H1–H4.
- §3 — BGD theory, original update rules and prior work.
- §4 — Task-agnostic protocol and controlled exposure.
- §5 — VG-BGD and Equations (10)–(19).
- §6 — Experimental design and M1–M8.
- §7 — Metrics, statistics and computational budgets.
- §8 — Threats to validity.
- §9 — Work packages.
- §10 — Contribution and decision rules.

Create a formal traceability ledger connecting each proposal requirement to:

- Exact proposal section.
- Mathematical requirement.
- Source implementation.
- Configuration.
- Unit or integration test.
- Relevant experiment.
- Generated evidence.
- Current scientific conclusion.
- Remaining work.
- Blocking dependency, if any.

Use statuses:

```text
VERIFIED_COMPLETE
IMPLEMENTED_UNVERIFIED
EXECUTED_SUPPORTED
EXECUTED_UNSUPPORTED
EXECUTED_INCONCLUSIVE
IMPLEMENTATION_DEFECT
METHODOLOGICAL_DEFECT
NOT_IMPLEMENTED
NOT_EXECUTED
BLOCKED
NOT_APPLICABLE_WITH_JUSTIFICATION
```

A feature passing a unit test is not automatically an experimentally demonstrated research result.

A completed experiment is not automatically evidence supporting its hypothesis.

If the proposal PDF is unavailable on the server, first search the repository and accessible research directories for an exact copy.

If no copy is recoverable, use the proposal specifications reproduced in this directive temporarily, record the absence explicitly, and avoid claiming direct verification of the missing original.

Do not silently substitute a different research document.

## 0.2 Preserve the exact research setting

The principal learning problem is:

**Supervised, online, task-free/task-agnostic continual learning under unknown environmental nonstationarity.**

The learner:

- Receives the current inputs.
- Makes pre-update predictions.
- Subsequently observes the lawful current training labels.
- Updates its posterior online.
- Uses one shared classifier.
- Uses one global output head.
- Does not receive task IDs.
- Does not receive distribution identities.
- Does not receive change-point labels.
- Does not receive future stream observations.
- Does not receive true transition durations.
- Does not receive true drift rates.
- Does not receive mixture coefficients.
- Does not access held-out evaluation labels.
- Does not replay stored historical training examples in the proposed main methods.

The private evaluator may know distribution identities, stream schedules, source assignments and held-out domain labels.

This information must not enter the learner's adaptation mechanism.

Never introduce:

- Oracle task-boundary resets.
- Per-task classification heads.
- Task-ID-based inference.
- Hidden source-specific routing.
- A replay buffer in the main method.
- Future-aware adaptation schedules.
- Test-set-informed diffusion.
- Oracle selection of historical parameters.
- Evaluator-derived importance scores in deployable training.

A scientifically useful method that violates these conditions is a different research setting and must not be presented as satisfying the proposal.

## 0.3 Preserve algorithmic identities

Maintain distinct, versioned implementations for:

1. Original-source BGD.
2. A source-faithful modern compatibility implementation.
3. The existing independent BGD implementation, if retained.
4. Original proposal VG-BGD.
5. Constant diffusion.
6. Global volatility-gated diffusion.
7. Surprise-only diffusion.
8. Detector-only BGD.
9. Original VG-BGD ablations.
10. New experimental VG-BGD variants.
11. External published methods.

Do not silently overwrite original algorithms with later experimental changes.

A correctness repair must be explicitly identified as such.

A new research mechanism must have a separate mathematical definition, identifier and configuration.

## 0.4 Git rules

Use `main` only.

Do not create:

- Feature branches.
- Research branches.
- Pull requests.

Do not:

- Force-push.
- Rewrite published history.
- Delete old research evidence.
- Overwrite historical experimental artifacts.
- Discard uncommitted changes without inspection.
- Attribute old results to new source revisions.

Commit coherent, tested changes to `main`.

Keep code, tests, configurations, research specifications, experiment manifests and documentation synchronized.

Use atomic commits with descriptive messages.

Preserve prior research results even when they are unfavorable.

The historical `codex/mtech-verification-fixes` branch may be inspected as a source of provenance. Do not treat it as the new working branch.

## 0.5 Scientific honesty

Never fabricate or imply:

- Missing experiments were executed.
- Tests passed without execution.
- A checkpoint exists without verifying it.
- A run is reproducible merely because its summary exists.
- A favorable metric establishes lower forgetting.
- Batch observations represent independent scientific seeds.
- A method is novel without a defensible prior-art comparison.
- A result generalizes beyond the tested conditions.
- A published method was reproduced when only an approximation was implemented.

Negative results are legitimate research contributions.

A method that improves current prediction while substantially destroying historical performance has demonstrated a trade-off, not necessarily a solution.

## 0.6 Maintain two independently completable research tracks

The full project must not become blocked merely because VG-BGD fails.

Track A is independently valuable.

Track B is conditional on evidence.

Maintain separate progress and completion criteria for each.

---

# 1. ESTABLISH THE ACTUAL STARTING STATE

Before making scientific changes, inspect the live repository and execution environment.

Useful initial commands:

```bash
git status --short
git branch -avv
git log --all --oneline -40
git rev-parse HEAD
git remote -v
git diff
git diff --cached

nvidia-smi
```

Also inspect:

- Operating system.
- Python environment.
- PyTorch version.
- CUDA version.
- GPU model and VRAM.
- Available CPU and RAM.
- Existing training processes.
- Existing experiment jobs.
- Dataset locations.
- Checkpoint storage.
- Disk availability.
- Python dependencies.
- Experiment launch scripts.
- Tracking databases.
- Scheduler or process manager.

Do not kill or replace running experiments without determining what they are.

## 1.1 Audit the entire software repository

Inventory every relevant file and its role.

Investigate:

```text
src/drift_aware_bgd/
scripts/
configs/
tests/
docs/
results/
upstream/
```

These are expected areas, not guarantees of current layout.

Inspect every source module and every externally invoked entry point.

Build an explicit dependency graph connecting:

```text
Dataset
  → Stream generator
  → Environment scheduler
  → Learner interface
  → Prequential prediction
  → Drift detector
  → Posterior diffusion
  → BGD update
  → Checkpoint
  → Evaluation
  → Metrics
  → Statistics
  → Research report
```

Identify dead code, duplicate implementations, deprecated scripts and conflicting defaults.

Do not rely on file names to infer execution paths.

Use actual imports, function calls, CLI dispatch, configuration resolution and process commands.

## 1.2 Recover historical revisions

Investigate:

```text
main
codex/mtech-verification-fixes
```

And the server's historical working tree.

Record:

- Current commit.
- Relevant historical commits.
- Dirty worktree differences.
- Whether experiments used tracked or untracked modifications.
- Runtime source hashes.
- Configuration digests.
- Source provenance in manifests.
- Any mismatch between committed and executed code.

If a run used source code that cannot be reconstructed, retain its observations but lower its reproducibility status.

## 1.3 Recover all experiments

Locate the complete historical experiment registry.

Include:

- v5 runs.
- Essential 67 campaign.
- Early smoke tests.
- Baseline verification.
- Detector calibration.
- Q-matching calibration.
- Failed calibrations.
- Abandoned variants.
- Interrupted runs.
- Resumed runs.
- Excluded runs.
- Numerical stability investigations.

Record actual execution status.

Distinguish:

```text
PLANNED
QUEUED
RUNNING
COMPLETED_UNVERIFIED
VALIDATED
FAILED
INTERRUPTED
CANCELLED
INTEGRITY_FAILURE
```

## 1.4 Required initial deliverables

Create:

```text
docs/research_recovery/
    SYSTEM_INVENTORY.md
    PROPOSAL_TRACEABILITY.md
    CURRENT_RESEARCH_STATUS.md
    SOURCE_PROVENANCE.md
    HISTORICAL_EXPERIMENT_LEDGER.md
    UNRESOLVED_BLOCKERS.md
    EXECUTION_ENVIRONMENT.md
```

Each document must contain actual findings, not merely a template.

**Gate 1:** Establish what exists, what was executed, what was verified, and what remains unknown.

---

# 2. RECONSTRUCT AND VERIFY THE HISTORICAL v5 EVIDENCE

This is mandatory before any large new experiment.

The historical report identifies a 12-condition comparison involving:

- R = 0.
- R = 200.
- R = 3200.

And:

- Original BGD.
- Matched constant diffusion.
- Global volatility-gated diffusion.
- Selective VG-BGD.

The reported conclusion is that selective VG-BGD improves prequential NLL relative to unmodified BGD but loses considerable historical retention, while constant diffusion reportedly dominates the gated methods.

Independently verify this.

## 2.1 Reconstruct exact executed code

Inspect the historical optimizer implementation and every dependency affecting numerical results.

Verify:

- Posterior initialization.
- Standard deviation initialization.
- Mean-update coefficient.
- Gradient reduction.
- Monte Carlo sampling.
- Prediction aggregation.
- Data transforms.
- Data ordering.
- Sample reuse.
- Random seeds.
- Drift-detector calibration.
- Process-Q allocation.
- Evaluation logic.
- Checkpoint serialization.
- Hardware precision.
- Learning-rate conventions.
- Gradient clipping.
- Variance clamps.

Pay special attention to the original BGD implementation's sum-gradient convention.

If a mean-reduced minibatch loss is used, determine whether gradients are multiplied by batch size to match the original summed objective.

This matters substantially when comparing batch sizes 128 and 512.

A source-fidelity difference is not a cosmetic implementation detail.

## 2.2 Establish baseline parity

Distinguish:

**BGD-Legacy:** The original unmodified historical source.

**BGD-Modern:** A minimally adapted compatibility implementation.

**BGD-Control:** The reference algorithm executed through the current research framework.

Demonstrate numerical equivalence where mathematically expected.

If the official source is imported or updated, preserve:

- Original license.
- Commit provenance.
- Unmodified snapshot.
- Compatibility patch.
- Patch explanation.
- Numerical tests.

Do not assume previously mentioned historical commit hashes are current. Verify them.

The prior research plan identified an original-source commit:

```text
275cab5dfd653d45863ba86fd547dec8d3e4f272
```

Verify this commit against the actual official repository before using it as a pinned provenance reference.

## 2.3 Recover checkpoints

For every historical run, inventory:

- Posterior means.
- Posterior standard deviations.
- Optimizer state.
- Detector state.
- Stream cursor.
- Data sampler state.
- Training RNG.
- CUDA RNG.
- Evaluation RNG.
- Configuration.
- Model architecture.
- Checkpoint hash.
- Source fingerprint.

Determine whether the run can resume deterministically.

If checkpoints are absent, preserve immutable traces and record the replay limitation.

## 2.4 Independently recompute metrics

Read raw prequential and evaluation traces.

Recompute:

1. Mean prequential negative log likelihood.
2. Prequential accuracy.
3. Historical retention AUC.
4. Final mean domain accuracy.
5. Equation (20) final forgetting.
6. Maximum historical accuracy loss.
7. Brier score.
8. Expected calibration error.
9. Detector alarm count.
10. Event-matched detector recall.
11. Detection latency.
12. False alarms per 1,000 minibatches.
13. Cumulative injected process variance.
14. Posterior contraction.
15. Compute expenditure.
16. GPU utilization and runtime, where recorded.

For predictive NLL, distinguish:

\[
-\log\left(
\frac1K\sum_{k=1}^{K}p(y\mid x,\theta^{(k)})
\right)
\]

from:

\[
-\frac1K\sum_{k=1}^{K}\log p(y\mid x,\theta^{(k)}).
\]

These are different quantities.

Use the prespecified predictive definition consistently.

For Equation (20), implement:

\[
FN=
\frac{1}{J-1}
\sum_{j=1}^{J-1}
\left[
\max_{t\in\mathcal T_j}a_{j,t}
-a_{j,N}
\right].
\]

Ensure that the evaluation windows correspond to the proposal.

Do not label a first-acquisition-to-final difference as Equation (20).

Recompute historical AUC from the accuracy trajectory using an explicitly documented time-weighting convention.

Do not average irregularly spaced checkpoints as though they were equally spaced unless that was the declared metric.

## 2.5 Independently verify process-Q matching

For each method:

\[
Q_{\text{total}}=
\sum_{t=1}^{T}\sum_{i=1}^{d}Q_{t,i}.
\]

Verify:

- Every Q is nonnegative and finite.
- Injection occurs before the BGD update.
- Standard deviations are recomputed from the diffused variances.
- Q uses the intended initial-variance scaling.
- Cap and floor parameters are interpreted correctly.
- Validation matching is independent of scientific test outcomes.
- Realized process variance is accurately logged.

Report:

- Raw total Q.
- Total Q per parameter.
- Total Q per update.
- Total Q per example.
- Initial-variance-normalized Q.
- Q by layer.
- Q over time.
- Q by detector state.
- Q by original posterior-confidence level.

Distinguish validation-matched Q from realized scientific-stream Q.

A competitor must not be calibrated using the realized Q expenditure of the held-out scientific test run.

## 2.6 Historical evidence report

Create:

```text
results/research_recovery/
    source_integrity.json
    experiment_integrity.csv
    independently_recomputed_metrics.csv
    original_primary_comparisons.csv
    q_budget_comparisons.csv
    detector_audit.csv
    checkpoint_inventory.json
    verification_report.json
```

Also create:

```text
docs/research_recovery/
    V5_EVIDENCE_REASSESSMENT.md
```

Include disagreements between reported and independently computed metrics.

Never silently repair historical data.

If a historical artifact is wrong, create a corrected derived artifact and preserve the original.

**Gate 2:** The v5 scientific interpretation must be tied to verified metrics and the actual executed source.

---

# 3. AUDIT THE BAYESIAN LEARNING PIPELINE FROM FIRST PRINCIPLES

Do not limit this audit to checking that code executes.

Verify whether the mathematics is implemented correctly.

## 3.1 Original BGD

The foundational posterior is:

\[
q_t(\theta)=
\prod_i\mathcal N(
\theta_i;\mu_{t,i},\sigma_{t,i}^2).
\]

Draw:

\[
\theta^{(k)}
=
\mu+\sigma\odot\epsilon^{(k)},
\qquad
\epsilon^{(k)}\sim\mathcal N(0,I).
\]

Define:

\[
\bar g_i=
\frac1K\sum_{k=1}^{K}
\frac{\partial L_t(\theta^{(k)})}
{\partial\theta_i},
\]

\[
\bar h_i=
\frac1K\sum_{k=1}^{K}
\frac{\partial L_t(\theta^{(k)})}
{\partial\theta_i}
\epsilon_i^{(k)}.
\]

The original approximate BGD update is:

\[
\mu_i^+
=
\mu_i-\eta\sigma_i^2\bar g_i,
\]

\[
\sigma_i^+
=
\sigma_i
\left[
\sqrt{
1+\left(\frac{\sigma_i\bar h_i}{2}\right)^2
}
-
\frac{\sigma_i\bar h_i}{2}
\right].
\]

Verify these against the original paper and implementation.

Investigate:

- Correct gradient accumulation.
- Correct stochastic perturbation reuse.
- Whether sampling truly occurs for every intended optimizer type.
- Correct mean restoration after sampling.
- Whether the inference model uses posterior means or MC predictions.
- Whether the MC gradient samples are independent.
- Whether random streams are inadvertently coupled.
- Numerical stability of the standard-deviation update.
- Posterior-state consistency.
- Proper behavior for zero gradients.
- Proper behavior near variance floors.

Use analytical scalar examples and small networks.

For the variance update, test stable numerical formulations instead of allowing cancellation or overflow.

Never label a numerically stabilized modification as an exact paper reproduction until equivalence has been established in the relevant operating region.

## 3.2 Audit the detector

The proposal defines:

\[
S_t=
-\frac1B
\sum_b
\log p_{t-1}(y_{t,b}\mid x_{t,b}),
\]

using predictions made before the current training update.

It also uses lagged diagnostics:

\[
D_{t-1}=
\frac1d
KL(q_{t-1}\|q_{t-2}),
\]

and gradient-conflict evidence:

\[
C_{t-1}
=
1-
\frac{
\langle m^{short}_{t-1},m^{long}_{t-1}\rangle
}{
\|m^{short}_{t-1}\|
\|m^{long}_{t-1}\|+\epsilon
}.
\]

The normalized combination is:

\[
u_t=
a_Sz_t^{(S)}
+a_Dz_{t-1}^{(D)}
+a_Cz_{t-1}^{(C)}.
\]

Persistence is:

\[
h_t=
\max(0,h_{t-1}+u_t-\kappa).
\]

Volatility is:

\[
V_t=
\operatorname{clip}
\left(
\frac{h_t-\tau_{low}}
{\tau_{high}-\tau_{low}},
0,1
\right).
\]

Audit the actual implementation of these equations.

Particularly verify:

1. Predictions are committed before current labels influence learning.
2. Current labels are used only after prediction.
3. Current surprise can influence the current diffusion decision.
4. KL and gradient-conflict signals are properly lagged.
5. Posterior motion caused by the current update cannot influence the preceding decision.
6. Calibration statistics are derived from lawful calibration data.
7. Detector state is checkpointed.
8. Detector state is not secretly reset at true drift boundaries.
9. Hidden stream metadata never enters the learner.
10. All diagnostics use consistent scaling.

Create tests that deliberately poison or randomize evaluator-only hidden metadata.

The learner's trajectory should remain unaffected under matched lawful observations and RNG states.

## 3.3 Audit process variance

Original VG-BGD uses:

\[
v^-_{t,i}
=
\sigma_{t-1,i}^{2}+Q_{t,i},
\]

where:

\[
G_{t,i}
=
\operatorname{clip}
\left(
\frac{\sigma_{t-1,i}^{2}}
{\sigma_{0,i}^{2}+\epsilon},
g_{\min},1
\right),
\]

and:

\[
Q_{t,i}
=
\sigma_{0,i}^{2}
\min(q_{\max},\alpha V_tG_{t,i}).
\]

Check the exact implementation.

Distinguish:

- Adding variance.
- Adding standard deviation.
- Multiplying standard deviation.
- Changing the posterior mean.
- Applying diffusion before versus after the update.

These are different algorithms.

The proposal requires additive process variance before the BGD likelihood update.

The posterior update must then use the predictive-prior standard deviation.

## 3.4 Mathematical validation

Build independent tests for:

- Scalar Gaussian parameters.
- Two-dimensional diagonal Gaussian parameters.
- Constant gradients.
- Quadratic losses.
- Flat losses.
- Strongly curved losses.
- Tiny variances.
- Large variances.
- Zero diffusion.
- Maximum capped diffusion.
- Saturated gates.
- Inactive volatility.
- Persistent volatility.
- Identical model states.
- Nonfinite inputs and numerical failure handling.

Require explicit assertions for mathematical invariants.

## 3.5 End-to-end stage audit

For every training step, conceptually distinguish:

```text
Step 1: Receive current inputs.
Step 2: Predict with existing posterior.
Step 3: Commit prequential predictions.
Step 4: Observe lawful current training labels.
Step 5: Compute current surprise.
Step 6: Retrieve lagged posterior/gradient diagnostics.
Step 7: Update detector state.
Step 8: Compute volatility.
Step 9: Allocate process variance.
Step 10: Construct predictive prior.
Step 11: Sample weights.
Step 12: Compute gradients.
Step 13: Apply original BGD update.
Step 14: Compute diagnostics for the next step.
Step 15: Persist relevant state and traces.
```

Instrument stage boundaries where useful.

If a final metric is unreasonable, inspect the earliest intermediate stage whose output violates expectations.

**Gate 3:** Establish mathematical and causal validity before changing the algorithm.

---

# 4. INVESTIGATE WHY SELECTIVE VG-BGD DAMAGES HISTORICAL RETENTION

This is the highest-priority algorithmic research question.

Do not presume the answer.

The current observations are consistent with several possible explanations.

Develop independent tests for competing hypotheses.

## 4.1 Hypothesis A — Self-reinforcing uncertainty inflation

The original gate depends on the posterior variance itself.

Process diffusion increases that variance.

Therefore, diffusion may make previously protected parameters less protected.

Investigate whether:

\[
\sigma_{t,i}^{2}\uparrow
\Rightarrow
G_{t+1,i}\uparrow
\Rightarrow
Q_{t+1,i}\uparrow.
\]

This is a potential feedback mechanism, not an established fact.

Measure, across layers and time:

- Posterior variance quantiles.
- Variance ratios to initialization.
- Gate quantiles.
- Fraction of gates near one.
- Fraction of gates at their floor.
- Gate-saturation duration.
- Parameters transitioning from protected to unprotected.
- Cumulative parameter-specific Q.
- Fraction of total Q allocated to high-gate parameters.
- Fraction of total Q allocated to low-gate parameters.

Analyze these quantities specifically during periods when Q is active.

Do not use only final-checkpoint distributions.

## 4.2 Hypothesis B — Uncertainty is not historical importance

Small posterior variance may not identify parameters that preserve previous knowledge.

Investigate correlations between:

- Posterior uncertainty.
- Historical-domain gradient sensitivity.
- Fisher-like importance.
- Parameter perturbation sensitivity.
- Historical-domain accuracy loss.
- Parameter update magnitude.
- Directional interference.

Use evaluator-only historical data for retrospective analysis.

Do not feed those evaluator-derived importance statistics into the online learner.

If an importance-based deployable variant is developed, calculate its importance strictly from lawful past training observations.

Measure whether importance-based protection is more informative than uncertainty-based protection.

## 4.3 Hypothesis C — Gradient interference

VG-BGD may enable larger updates in directions that improve the current distribution but damage previous domains.

Investigate:

- Current-stream gradient.
- Posterior-scaled current update.
- Historical-domain evaluator gradients.
- Update cosine similarities.
- Gradient conflict.
- Layer-wise update norms.
- Correlation between harmful updates and retention loss.
- Whether a small parameter subset dominates forgetting.

Separate gradient interference from posterior variance inflation.

Interventions should isolate whether the damage is primarily due to:

- Larger overall mean updates.
- Larger uncertainty.
- Wrong parameter selection.
- Wrong update direction.
- Repeated adaptation.
- Temporal mismatch.

## 4.4 Hypothesis D — Detector feedback

The detector may react partly to the effects of its own adaptation.

Possible loop:

```text
External distribution change
    ↓
Detector activation
    ↓
Posterior diffusion
    ↓
Changed predictive uncertainty and updates
    ↓
Changed surprise/KL/gradient diagnostics
    ↓
Sustained detector activation
    ↓
More diffusion
    ↓
Excessive plasticity
    ↓
Historical forgetting
```

Test whether detector signals decline appropriately after adaptation.

Compare:

- Exogenous distribution-change windows.
- Detector activation windows.
- Diffusion windows.
- Posterior contraction.
- Retention deterioration.

Use causal intervention experiments to distinguish the environment-driven and model-driven contributions.

For example, compare the same underlying stream with the diffusion mechanism disabled while retaining passive detector measurements.

Avoid claiming causality from temporal correlation alone.

## 4.5 Hypothesis E — Incorrect timing of diffusion

Even when methods inject the same total Q, their temporal allocation differs.

Measure:

- Q before transitions.
- Q during transitions.
- Q after transitions.
- Q during stationary exposure.
- Q during recovery.
- Q during later recurrence.

Investigate whether gated diffusion concentrates plasticity at especially damaging points.

Compare constant, global and selective methods with matched Q budgets.

Investigate both timing and parameter allocation.

## 4.6 Hypothesis F — Excessive cumulative diffusion

A small per-update Q may accumulate into excessive total uncertainty.

Investigate:

- Total cumulative Q.
- Q per parameter.
- Q per layer.
- Repeated activation.
- Effective posterior variance after contraction.
- Whether the mechanism continually replenishes uncertainty.
- Whether cumulative Q correlates with long-term retention loss.

Distinguish cumulative Q expenditure from the remaining posterior variance.

The posterior may contract between diffusion events.

## 4.7 Hypothesis G — Detector miscalibration

Investigate whether the detector's effective activation scale is incorrect.

Possible causes:

- Surprise standardized against an inappropriate reference.
- Too-small scale floors.
- Incorrect KL normalization.
- Gradient-conflict instability.
- Persistent CUSUM accumulation.
- Wrong decay convention.
- Poor stationary false-alarm control.
- Calibration on streams not representative of scientific deployment.

Evaluate detector quality independently of learning quality.

A detector identifying a real change does not prove that diffusion is an appropriate response.

## 4.8 Hypothesis H — Methodological or metric error

Investigate whether observed forgetting is influenced by:

- Incorrect evaluation windows.
- Model inference mismatch.
- Inconsistent checkpoint selection.
- Different source revisions.
- Unbalanced realized exposure.
- Incorrect preprocessing.
- Confounded random seeds.
- Different training budgets.
- Accidental variation in BGD gradient scaling.
- Checkpoint corruption.
- Incorrect source-domain labels in evaluator traces.

Distinguish algorithmic failure from measurement failure.

## 4.9 Required diagnostic figures

Generate reproducible plots showing:

1. Prequential NLL versus training step.
2. Prequential accuracy versus step.
3. Per-domain accuracy versus step.
4. Historical retention AUC trajectories.
5. Final forgetting decomposition by domain.
6. Surprise versus step.
7. Posterior KL versus step.
8. Gradient conflict versus step.
9. CUSUM versus step.
10. Volatility versus step.
11. Q versus step.
12. Cumulative Q versus step.
13. Posterior variance-ratio quantiles.
14. Gate saturation.
15. Layer-wise Q.
16. Parameter-wise cumulative Q.
17. Gradient/update norms.
18. Detector activation versus true shift windows.
19. Retention deterioration aligned with Q events.
20. Adaptation–retention Pareto comparisons.

Every figure must identify its source runs and source revision.

## 4.10 Root-cause report

Create:

```text
docs/research_recovery/
    VG_BGD_ROOT_CAUSE_REPORT.md
```

For each candidate explanation include:

```text
Hypothesis
Theoretical justification
Relevant implementation
Observable predictions
Existing supporting evidence
Counterevidence
Required intervention
Experimental result
Remaining uncertainty
Confidence level
Scientific conclusion
```

A hypothesis must not be marked established solely because it seems plausible.

**Gate 4:** Produce a defensible explanation of the current failures, with uncertainty and counterevidence explicitly recorded.

---

# 5. REPAIR GENUINE DEFECTS BEFORE DEVELOPING NEW ALGORITHMS

Separate:

**Software correctness defects**

from:

**Legitimate scientific limitations.**

Examples of defects requiring repair:

- Wrong BGD update equations.
- Wrong gradient reduction.
- Incorrect posterior initialization.
- Wrong KL direction.
- Incorrect process-Q scaling.
- Wrong prediction/update ordering.
- Hidden information leakage.
- Broken checkpoint restoration.
- Incorrect metric aggregation.
- Incorrect experiment matching.
- Incorrect RNG separation.
- Inconsistent evaluation semantics.

A legitimate failure of the proposed uncertainty gate is not automatically a software bug.

Preserve original VG-BGD as a reference implementation.

Where necessary, maintain:

```text
vg_bgd_original
vg_bgd_corrected
```

Only create a corrected identity if a scientifically material defect actually exists.

Document:

- What was wrong.
- Why it was wrong.
- Which experiments were affected.
- Whether previous evidence remains usable.
- How the fix was tested.
- Which calibrations must be repeated.
- Which experiments must be rerun.

Do not compare new corrected training against old uncorrected training without disclosing the mismatch.

---

# 6. RESEARCH NEW VG-BGD VARIANTS SYSTEMATICALLY

Do not start by implementing an unlimited collection of novel mechanisms.

Design interventions that address observed failures.

The following candidates are **research extensions**, not mechanisms already established by the original proposal.

Maintain their own method identities and mathematical specifications.

## Variant A — Cumulative process-variance control

### Hypothesis

VG-BGD may over-spend posterior diffusion across prolonged streams, causing excessive plasticity.

Define:

\[
Q^A_{t,i}
=
b_{t,i}Q^{VG}_{t,i},
\]

with:

\[
0\le b_{t,i}\le1.
\]

The budget controller may depend only on causal historical state.

Investigate:

- Global cumulative Q budget.
- Per-layer cumulative budget.
- Per-parameter budget.
- Leaky budget accumulator.
- Refractory period after high diffusion.
- Budget replenishment tied to lawful online evidence.
- Saturation-aware suppression.

Do not use known task boundaries to reset a budget.

Define budget units explicitly:

- Raw variance.
- Initial-variance-normalized variance.
- Per-example expenditure.
- Per-update expenditure.

Analyze stability across batch sizes.

### Required comparisons

- Original VG-BGD.
- Bounded-Q VG-BGD.
- Constant Q with matched total budget.
- Global gated Q with matched total budget.
- Budget-disabled ablation.

Test whether improvements are due to better temporal allocation or simply lower total diffusion.

---

## Variant B — Stable confidence or importance reference

### Hypothesis

The uncertainty gate is potentially self-referential: process noise increases the very variance used to decide future selectivity.

Consider a separate historical confidence state:

\[
c_{t,i}.
\]

Construct:

\[
G^B_{t,i}
=
f(\sigma_{t-1,i}^{2},c_{t-1,i}).
\]

The function must be precisely defined and bounded.

Possible references:

- Slowly updated posterior confidence.
- A conservative historical variance anchor.
- Online accumulated gradient sensitivity.
- Fisher-like historical statistics.
- A diffusion-insensitive confidence estimate.

Explicitly distinguish posterior uncertainty from importance.

If using Fisher-like information, do not call it posterior variance.

Test whether the anchor remains stable under injected Q.

Test whether it eventually permits legitimate adaptation.

A permanently frozen learner is not a successful task-agnostic continual learner.

### Required ablations

- Original uncertainty gate.
- Stable reference only.
- Stable reference with volatility.
- No reference.
- Matched-Q constant diffusion.
- Matched-Q global diffusion.

Account for all additional memory.

---

## Variant C — Feedback-aware diffusion deactivation

### Hypothesis

The detector may continue demanding increased plasticity even after useful adaptation has occurred.

Investigate:

- Volatility hysteresis.
- Faster decay after stabilization.
- Separate rise/decay time constants.
- Detector cooldown.
- Bounded repeated-alarm response.
- Adaptation-actionability signals.
- Post-diffusion suppression.
- Uncertainty-recovery criteria.

Do not use hidden transition completion times.

The controller must be causal.

Distinguish this mechanism from Variant A's cumulative budget.

A controller that merely injects less Q may show retention improvements without introducing scientifically meaningful selectivity.

Therefore use matched-Q controls.

### Required ablations

- Immediate response.
- Persistent response.
- Cooldown enabled/disabled.
- Hysteresis enabled/disabled.
- Original volatility decay.
- Modified decay.
- Matched total Q.

---

## Variant D — Two-timescale posterior

This is a secondary exploratory direction explicitly permitted by §6.3 of the proposal.

Investigate only after simpler mechanisms are understood.

Potential design:

- Slowly adapting posterior.
- Rapidly adapting posterior.
- Causal prediction combination.
- A lawful online mechanism for exchanging or integrating information.

Do not use task identities to choose between posteriors.

Do not introduce oracle prediction routing.

Specify:

- Both posterior distributions.
- Update objectives.
- Coupling.
- Initialization.
- Prediction rule.
- Memory overhead.
- Additional sampling.
- Compute overhead.
- Numerical stabilization.
- How historical information is preserved.
- How new knowledge is consolidated.

Compare against:

- Original BGD.
- Original VG-BGD.
- Constant diffusion.
- Equal-memory controls.
- Matched-compute controls.

Do not claim that simply doubling posterior state establishes a better Bayesian continual-learning method.

---

## 6.5 Additional mechanisms

You may ideate additional mechanisms if the root-cause evidence identifies a specific unresolved failure.

However, every new candidate must have:

1. A concrete problem it solves.
2. A mathematical specification.
3. A falsifiable prediction.
4. A causal implementation.
5. A minimal control.
6. An ablation.
7. A computational-cost model.
8. An explicit scientific stop rule.
9. A novelty comparison.
10. A frozen validation protocol.

Do not introduce arbitrary architectural complexity.

Do not combine several individually unverified ideas into one large method.

## 6.6 Sequential experimental strategy

Prioritize by:

- Relevance to the diagnosed failure.
- Scientific information gain.
- Mathematical simplicity.
- Ability to isolate causality.
- Computational cost.
- Plausibility of overcoming matched constant diffusion.
- Distinction from prior art.

Test one mechanism at a time first.

Only investigate combinations if individual components demonstrate distinct and complementary benefits.

---

# 7. CONDUCT A SOURCE-GROUNDED PRIOR-ART REVIEW

Read original research papers, not merely abstracts.

Inspect published implementations where available.

Verify bibliographic details and the exact algorithms used.

Start with:

1. Original BGD and online variational Bayes.
2. Official BGD implementation.
3. FOO-VB.
4. Li, Boyd, Smyth and Mandt, NeurIPS 2021, irregular distribution shifts and Bayesian online learning.
5. Variational Continual Learning.
6. Bayesian online change-point detection.
7. Concept-drift adaptation.
8. Posterior tempering and resetting.
9. Bayesian parameter dynamics.
10. Online uncertainty estimation.
11. Gradient-based importance estimation.
12. Metaplasticity from Synaptic Uncertainty (MESU).
13. BiMU (ICML 2026).
14. Stability–plasticity control.
15. Bayesian continual learning without task IDs.
16. Continual posterior approximation and uncertainty calibration.
17. Online adaptive process noise.
18. Multiple-timescale Bayesian adaptation.

Extend the search to recent relevant research.

Do not assume that novelty follows from a new name or novel combination of familiar components.

## 7.1 Literature comparison requirements

For every closely related paper, record:

```text
Title
Authors
Publication venue/year
DOI/arXiv link
Code repository
Research setting
Whether task IDs are available
Whether boundaries are available
Whether replay is used
Posterior family
Adaptation mechanism
Detector mechanism
Mathematical objective
Resource requirements
Published experimental evidence
Main limitations
Direct overlap with our method
Actual remaining novelty boundary
```

Read the most relevant papers end-to-end.

Inspect the original equations and algorithms.

Separate:

- Established prior work.
- Direct reproduction.
- Adaptation of an existing idea.
- Empirical modification.
- Potential original contribution.
- Unverified novelty.

## 7.2 Novelty classification

For each proposed mechanism classify:

```text
POTENTIALLY_DISTINCT
ADAPTATION_OF_PRIOR_ART
EMPIRICAL_VARIATION
KNOWN_MECHANISM
INSUFFICIENTLY_DISTINGUISHED
NOVELTY_UNRESOLVED
```

Do not claim originality without adequate comparison.

## 7.3 Required deliverable

Create:

```text
docs/research_recovery/
    PRIOR_ART_AND_NOVELTY_BOUNDARY.md
    LITERATURE_EVIDENCE_MATRIX.md
```

Identify which scientific contributions remain defensible if VG-BGD fails.

---

# 8. BUILD A STAGED, COMPUTATIONALLY RESPONSIBLE EXPERIMENTAL PROGRAM

Do not immediately launch the full factorial grid.

The original proposal's primary controlled design uses:

- Five domains.
- Twenty thousand scheduled minibatch calls.
- Batch size 128.
- Target exposure 4,000 batch-equivalents per domain.
- Ten Monte Carlo gradient samples as the planning convention.

The historical v5 exploratory campaign uses batch size 512.

**Do not silently treat B=512 as the proposal's original B=128 protocol.**

Both may be scientifically useful, but they are distinct configurations.

## Stage 8A — Mathematical verification

Before expensive GPU jobs, run:

- BGD analytical tests.
- Gradient-scaling tests.
- Posterior-update tests.
- Q-injection tests.
- Detector causality tests.
- RNG tests.
- Schedule tests.
- Hidden-state leakage tests.
- Metric tests.
- Checkpoint tests.
- Resume-equivalence tests.

Every mathematical invariant must have a targeted test.

## Stage 8B — GPU engineering pilot

Determine actual server throughput.

Measure:

- GPU type.
- VRAM.
- CUDA compatibility.
- Training samples per second.
- Minibatches per second.
- Monte Carlo overhead.
- Evaluation overhead.
- Checkpoint overhead.
- Detector overhead.
- Peak allocated GPU memory.
- GPU utilization.
- CPU bottlenecks.
- Data-loader throughput.

Record observed measurements.

Do not infer runtime from theoretical FLOPs alone.

Use appropriate GPU-first execution when CUDA is available, while preserving numerical fidelity.

Do not blindly substitute libraries if doing so changes algorithm semantics.

## Stage 8C — Focused diagnostic experiments

Begin with a scientifically informative shift duration, preferably:

```text
R = 200
```

Then investigate R=0 and R=3200.

Compare:

- Original BGD.
- Matched constant Q.
- Original VG-BGD.
- One new variant.

Use controlled environments.

The diagnostic run must be long enough to include meaningful distribution changes and later historical retention measurements.

A run that stops before the first transition is not a valid adaptation comparison.

## Stage 8D — Validation and calibration

Tune using only:

- Lawful training-derived validation streams.
- Independent calibration streams.
- Prespecified development configurations.

Never use scientific held-out test outcomes to select hyperparameters.

When previous test results have already influenced research design, classify later investigations using