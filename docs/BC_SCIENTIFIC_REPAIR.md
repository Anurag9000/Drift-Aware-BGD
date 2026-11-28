# B/C Scientific Repair and Fresh Rerun Protocol

**Current fresh protocol:** bc-fresh-b512-sum-v5-stable-mean. V5 supersedes v4 after the B512 drift-fit run diverged at the first unseen-domain boundary; v2–v4 plans and all artifacts remain unchanged.

**Scope:** original research proposal (5 November 2026), hypotheses H1–H4, method families M1–M8. **Status: proposed fixes; all training and scientific outcomes remain unverified until actually run.**

The old 67-job results are on branch codex/mtech-verification-fixes. Different source fingerprints occur, checkpoints were not pushed, and some manifests specify mean-gradient BGD while the committed original implementation uses summed likelihood gradients. Do not merge those old outcomes into the new experiment and call them independently reproduced. Old reports remain immutable.

### Boundary stability correction in v5

The v2 B512/sum configuration failed its first stationary calibration run at
step 6. The v3 attempt used `std_init=0.015`, `mean_eta=4` and failed at step
13. Both failures showed runaway posterior values and nonfinite prediction
logits. A separate B128 reference run with the pinned continuous Permuted
MNIST settings (`std_init=0.06`, `mean_eta=1`) completed 1,000 steps.

Independent 1,000-step B512 stability diagnostics at seeds 9901 and 9902
completed with `std_init=0.015`, `mean_eta=1`. However, v4's 20,000-step
`drift_fit_R0` run reached step 12,007 and failed with nonfinite prequential
surprise immediately after a domain change. At step 12,000 one hidden-layer
posterior standard deviation had grown to 0.407; subsequent posterior KL
increased from 0.0195 to 4.995e35 over six updates. This was an execution
instability, not a detector gate, and the v4 run remains failed evidence.

To isolate the update-size cause, two separate checkpoint-fork diagnostics
resumed from the v4 step-12,000 checkpoint at a new domain. `mean_eta=0.25`
failed at step 12,009. `mean_eta=0.1` remained finite through step 20,000,
including the later domain boundary; after 100 updates on the first new domain,
prequential accuracy was 0.814 and NLL 0.631. Because these are checkpoint
forks, they are sensitivity diagnostics only and cannot substitute for a clean
campaign run. V5 therefore freezes B512, summed gradients, the original update
equations, `std_init=0.015`, and `mean_eta=0.1`. This puts the initial mean
update coefficient at 2.5% of the B128 reference. No CUSUM, audit, or
scientific-validation threshold changes. The full 38-run v5 campaign must pass
all frozen gates; any gate failure stops the pipeline.

## Root causes, architectural findings, and fixes

1. **BGD loss reduction:** PyTorch cross-entropy returns a mean loss. The source BGD optimizer multiplies mean gradients by batch size, implementing the summed loss. The legacy experiment manifests instead record mean-gradient updates; with B=512, this fundamentally changes contraction and which parameters may be protected by the gate. The new configuration makes the two conventions explicit, defaults to source-original sum, and labels mean as a non-source ablation. There is no silent conversion of old results.
2. **Wrong forgetting equation:** The proposal defines final forgetting as the best historical post-acquisition accuracy minus the final accuracy. Previously the code used acquisition-reference minus final and could understate the true result. New summaries compute Eq. 20 and separately preserve the reference-to-final diagnostic.
3. **Detector suppresses gradual drift:** Stationary-only CUSUM threshold selection reached an upper threshold of 100 and could match abrupt events while missing smooth changes. The new offline selector searches ONLY stationary-safe threshold candidates using three independent R=0,200,3200 validation drift traces, choosing macro recall followed by normalized latency, then audits against three disjoint validation shift traces. No target scientific outcomes or test labels are used.
4. **False alarms versus unnecessary process noise:** A detector can inject nonzero Q even when no alarm is declared. All accepted policies must satisfy independent empirical stationary false-alarm, active-occupancy and closed-loop normalized-Q audits.
5. **Three-signal/persistence confounding:** Immediate and persistent policies have different calibrated thresholds, so raw false alarm differences do not identify one mechanism. They must be compared at matched false-alarm budgets and each independently audited in active feedback before supporting H2/H4.
6. **Gate non-identifiability:** The posterior variance ratio remained about 0.94 for many old runs, close to unprotected. Global and selective Q therefore nearly coincide, and the floor changes do not bind. New per-step gate-at-floor, near-unit and protected fractions and posterior-ratio p01/p10/p90/p99 reveal whether selectivity is a real intervention. The proposal's Q equation is NOT changed.
7. **Grossly unmatched constant Q:** Across old R200 treatments, constant diffusion injected about 1,500 times the cumulative selective Q. The new protocol fits constant diffusion separately for each rate using independent validation selective-Q traces. It also analytically fits global-diffusion strength to the same validation Q trajectory, and independently checks closed-loop realized Q for **both** controls. The target is refused if either control differs from selective cumulative Q by more than 10%.
8. **Exposure and evaluation confounds:** B512 and 20,000 updates give 10.24 million example presentations, four times the original proposal budget. The old stream recycles examples heavily and varying rate introduces additional event checkpoints. Report equalized exposure, common-checkpoint sensitivity, event alignment and separate batch effects; never infer a population trend from one realization.
9. **Weak transfer baselines:** Old Rotated MNIST and CIFAR adaptive pilots used legacy EMA, not proposed CUSUM VG-BGD, and the CIFAR baseline accuracy was very low. FOO-VB ran only 200 steps and VBS was incomplete. None of these supports the promised Bayesian generalization or superiority comparison.
10. **Source and metric integrity:** Old summaries reference multiple source fingerprints absent from main and no shared checkpoints; full replay is not available. The read-only audit verifies recorded SHA256s and source identities and recomputes Eq20 directly from unmodified JSONL accuracy histories. It does not upgrade old evidence to source-reproduced evidence.
11. **H4 and remaining controls:** Corrupted-label/normal sampling disturbances, A-B-C-A recurrence, independent drift-frequency tests and fully isolated persistence comparisons remain mandatory for the full proposal after the core algorithmic gate passes.
12. **One-run statistics:** One scientific seed is exploratory only, despite the independent calibration streams. Publication-level statistical confirmation still requires the original PDF's separate scientific seeds and test evaluation.

## Files and tests

- Source BGD gradient reduction: config.py and training.py. Sum = source default; mean = explicitly different algorithmic ablation. The upstream author code is unchanged.
- Exact Eq. 20: metrics.py includes best-post-acquisition forgetting plus a separately named reference-to-final alternative.
- Parameter evidence: optim.py and prior_dynamics.py log the posterior variance-ratio distribution, the protected parameter fraction and the fraction clamped to the floor.
- Legacy read-only verifier: scripts/audit_bc_evidence.py.
- Independent drift validation threshold selector: scripts/select_bc_detector.py.
- Staged rerun launcher: scripts/bc_rerun.py.
- Rate-wise validation-only global Q strength solver: scripts/fit_global_q.py.
- Optional post-core H4 and passive detector campaign: scripts/bc_followup.py.
- Go/no-go validator: scripts/analyze_bc_rerun.py.
- Semantic and campaign tests: tests/test_bc_repair_semantics.py and tests/test_bc_detector_campaign.py.

## Fresh staged run on mtechdeserver

~~~bash
git checkout main
git pull --ff-only origin main
python -m pip install -e ".[test,stats,plot]"
python -m pytest -q tests/test_bc_repair_semantics.py tests/test_bc_detector_campaign.py
bash scripts/run_source_first_pipeline.sh verify

# Optional, when old branch results are available in your local working tree:
python scripts/audit_bc_evidence.py \
  --legacy-root results/essential_67_b512 \
  --report results/bc_legacy_evidence_audit.json

python scripts/bc_rerun.py plan
tmux new -s bgd-bc-repair
set -o pipefail
python -u scripts/bc_rerun.py all --device cuda 2>&1 | tee bc_fresh_b512_v5.log

# Independent 12-cell comparison and a fail-closed verdict.
python scripts/analyze_bc_rerun.py \
  --root results/bc_fresh_b512_original_sum_v5_stable_mean
~~~

Detach tmux with Ctrl+B then D. Reattach with tmux attach -t bgd-bc-repair. The launcher resumes/reuses source-identical artifacts where supported and never silently overwrites a changed config.

### Inventory: 38 new training runs, B512 and sum-gradient BGD

| Category | Count | Gate |
|---|---:|---|
| Stationary normalizer, threshold and passive audit sources | 6 | Independent stationary false alarms |
| Active stationary feedback audits | 2 | Normalized unnecessary Q and alarms |
| Detector drift fitting and disjoint audit R=0,200,3200 | 6 | Holdout macro detection recall >= 0.5 |
| Per-rate VG-BGD selective Q fit | 3 | Validation-only, independent from scientific seed |
| Per-rate paired independent selective/constant/global Q audit | 9 | Both constant and global Q relative mismatch <= 10% |
| Research target: BGD, constant, global, selective at R=0,200,3200 | 12 | Both primary endpoints and exact Eq20 |
| **Total** | **38** | Strict staging; stop at any failed gate |

Scientific target filenames use primary_R{rate}_{mode}, rate in {0,200,3200}, mode in {none,proposal_constant,proposal_global,proposal_selective}. All 12 use training seed 902, batch 512, 20,000 minibatch updates, 10 posterior MC gradients, shared one-head classifier, no task IDs and original source BGD sum loss.

The detector calibration chooses thresholds only from candidates that satisfy the existing stationary false-alarm/occupancy budget, then independently audits its gradual-drift recall and stationary closed-loop Q. **A failed gate means stop and investigate; not that one should lower the gate until the result seems better.**

The result parser refuses mixed source fingerprints, non-512 batches, mean-gradient methods misreported as original, invalid traces, missing Eq20, unacceptable variance-budget mismatches and missing runs. It reports descriptive treatment effects and assesses whether >=2/3 rates exhibit >=1% NLL reduction with <=1 percentage-point retention loss. That is merely a provisional go/no-go condition, NOT publication-level statistical significance.

### Important limitation

This fresh 38-job suite is the **necessary targeted core repair**, not an assertion that all the proposal's B/C/D items will become A. If the detector and algorithm fail, report this as a scientific negative result. Following a successful go/no-go, separately preregister and run M4/M7 isolated active-audited detector ablations, H4 matched transient/recurrence experiments, reliable Rotated MNIST/CIFAR baselines, full FOO-VB and VBS comparisons, independent final test evaluation and actual multi-seed confirmation. Do not expand GPU work before the core gate passes.

Never rewrite published historical results, fabricate missing checkpoint artifacts, cherry-pick method variants based on scientific test outcomes, or force-push main.


## Optional post-core M2/H4 experiment stage: 10 further fresh runs

This stage is deliberately separate from the 38-run mechanism go/no-go. It
reuses only its PASSED source-matched detector stationary/closed-loop evidence,
not any historical old-branch result. Use it to create descriptive H4
evidence, not to claim isolated persistence superiority.

~~~bash
# Only after the 38-run core and its independent audits have completed.
python scripts/bc_followup.py plan
python -u scripts/bc_followup.py run --device cuda \
  2>&1 | tee bc_h4_followup.log
python scripts/bc_followup.py analyze
~~~

Ten jobs: one BGD + passive-CUSUM detector at R200; three pulse durations
(10, 50, 200 minibatches) each with original BGD and selective VG-BGD;
an A-B-A recurrence pair; and one stationary-chunks VG-BGD negative control.
All are B512, original-source summed-loss BGD, one research realization and
independently validated. The analytic report is stored in the new root's
analysis/h4_followup.json.

The full proposal additionally demands independent policy-specific active
audits for instantaneous, surprise-only, no-KL and no-gradient detectors;
new posterior-gate floor/power sensitivity under equalized Q; corrupted-label
negative controls; longer recurrence A-B-C-A; robust Rotated MNIST and CIFAR
learning; full comparable FOO-VB and VBS benchmarks; and repeated final-test
science seeds. **None is automatically certified by the fresh 38+10 runs.**
H2/H3/H4 become strong claims only if those experiments actually succeed and
independent confirmation is subsequently completed.

**Practical meaning of A:** code and scientific effect both independently
verified, not merely that a training program exits successfully. A scientifically
valid negative result remains negative, and must never be relabeled success.
