# Essential 67-run VG-BGD campaign — batch size 512

**Protocol:** batch-512, one research realization, 67 explicitly registered training jobs, source-first validation and frozen calibration.  
**Proposal:** *Drift Dynamics and Uncertainty-Guided Adaptation in Task-Agnostic Bayesian Continual Learning*, 5 November 2026, especially Sections 4–10, Algorithm 1 and comparator families M1–M8.  
**Commit status:** launcher and checks committed as source; **no V100 execution or successful scientific experiment is claimed here**.

## Intent and limits

The objective is to rapidly **falsify or support** (i) a rate-dependent BGD plasticity/retention response (H1); (ii) the usefulness of predictive surprise, lagged posterior KL and gradient conflict (H2); (iii) the proposed combination of a causal persistent detector and bounded, selective variance injection into the BGD predictive prior (H3); and (iv) resistance to overreaction to transient shifts (H4).

This is **not the fully powered study** specified by the PDF. The PDF originally required at least five independent scientific seeds, three severity levels, and matched Bayesian external baselines. This campaign uses **one fixed training-stream/model RNG realization** (research seed 902) for every research condition. The eleven separate calibration/audit source RNG identities are required for independent false-alarm checks, not research replicates. No multi-seed hypothesis testing, generalization guarantee or statistically significant effect may be claimed from one realization.

**Mandatory parameter amendment:** All 67 training jobs have `stream.batch_size=512`. Main BGD runs retain 20,000 minibatch updates and K=10 sampled gradients per update. Consequently every main job processes **10,240,000 training example presentations**, compared to **2,560,000** in the proposal's original B=128 design. The original proposal's equal per-domain *batch-equivalents* are preserved by the primary planner, but the example exposure and update statistics are no longer comparable to its originally stated budget. The historical-style source run is an exception in update count: it changes 93,800 B128 calls to 23,450 B512 calls so its total number of observed examples remains the same, while its sequential posterior-update semantics change. **It is not a reproduction of the exact 2019 training protocol.**

The core learner retains five permuted domains, a global ten-class classifier, original-source two-hidden-layer MLP, original BGD optimizer, fixed evaluator intervals, no replay and no access to task IDs, hidden shifts, mixture weights or test labels.

## How to run on the V100 server

From an already-pulled checkout on `main`:

~~~bash
python -m pip install -e ".[test,stats,plot]"

# First check source, upstream copies, all unit tests, and smoke tests.
bash scripts/run_source_first_pipeline.sh verify

# Enumerate the entire immutable 67-job plan without training.
python scripts/essential_67.py plan

# Execute all jobs, stopping immediately on a failure.
python scripts/essential_67.py run --device cuda

# Status of all individual model jobs.
python scripts/essential_67.py status
~~~

The thin wrapper `DEVICE=cuda bash scripts/run_essential_67.sh` invokes the same campaign. For staged execution:

~~~bash
python scripts/essential_67.py run --device cuda --through-job 12
python scripts/essential_67.py run --device cuda --from-job 13 --through-job 32
python scripts/essential_67.py run --device cuda --from-job 33
~~~

**Prerequisites:** Running a later slice requires the earlier calibration, independent passive audit, closed-loop audit and constant-Q files to exist. Do not run the primary stage before required proof artifacts pass. The command `ensure-run` validates an existing result or resumes an interrupted checkpoint where supported; a different frozen configuration is rejected rather than silently substituted. Each completed result is independently checked using `drift_aware_bgd validate` (neural VBS uses its own independent validator). An audit failure stops the run; the launcher does not auto-retune using scientific observations.

All artifacts live under `results/essential_67_b512/`. The folder contains a frozen `plan.json`, expanded per-job configs, the raw training/evaluation/environment traces, checkpoints, SHA256-linked calibrations and audits, and validation results. Do not overwrite this directory for a second protocol.

## Exact 67-job register

### 01 — Original BGD and historical-source sanity (1 job)

**01** `h01_historical_bgd`: 10-domain original-source continuous stream at batch 512, with 23,450 updates to preserve the original number of *example presentations*. Reproduce source update, checkpoint and inference behavior; do not describe the result as historical-paper metric parity.

### 02–12 — Independent stationary CUSUM and matched process-Q evidence (11 jobs)

**02** `c01_normalizer`: full three-signal robust median/MAD normalizer, disabled-detector stationary original BGD, reserved calibration seed 9701.

**03** `c02_threshold_9703`: frozen candidate threshold fit source 1, seed 9703.

**04** `c03_threshold_9704`: threshold fit source 2, seed 9704.

**05** `c04_threshold_9705`: threshold fit source 3, seed 9705. After 05, freeze CUSUM normalizer, threshold grid and selected operating point on the three disjoint stationary-validation streams. Target empirical ≤1 false alarm per 1,000 eligible batches and ≤5% active occupancy.

**06** `c05_audit_9706`: independently seeded passive stationary audit source 1.

**07** `c06_audit_9707`: passive source 2. After 07, enforce independent audit on the full detector. On the same detector-disabled source traces, fit separate threshold grids for the five alternative signal/persistence policies and independently audit each **passively** on 9706/9707 traces. Failure stops subsequent GPU work.

**08** `c07_closed_9720`: active selective VG-BGD under stationary conditions, closed-loop feedback audit source 1.

**09** `c08_closed_9721`: active closed-loop audit source 2. After 09, independently verify stationary false-alarm/occupancy and Q-injection bounds. The proof is specific to the **full** detector; it does not certify every alternative policy.

**10** `c09_q_9702`: validation-only selective-Q source 1.

**11** `c10_q_9710`: validation-only selective-Q source 2.

**12** `c11_q_9711`: validation-only selective-Q source 3. After 12, freeze the constant-diffusion control's average injected process variance budget. The result matches **mean added Q**, not timing, compute, total posterior variance or old-domain retention.

### 13–32 — Essential algorithmic comparison (20 jobs)

Twenty jobs are generated exactly by `p_R{R}_{mode}`, with R in **0, 50, 200, 800, 3200** and the following four methods **at each R**:

| Method ID suffix | Proposal role | Change relative to original BGD |
|---|---|---|
| `none` | M1 | No detector, Q=0, original posterior update |
| `proposal_constant` | M3 | Fixed process variance with independently derived mean-Q budget |
| `proposal_global` | M5 | Persistent three-signal CUSUM gates global Q |
| `proposal_selective` | M6 | Proposed persistent three-signal CUSUM and per-parameter uncertainty gate |

Exact ordering is rates outermost and methods innermost: jobs **13–16** R0; **17–20** R50; **21–24** R200; **25–28** R800; **29–32** R3200.

All runs use strong severity, 20,000 training calls, B512, Ktrain=10, Kpred=10 and paired training/permutation source identities. Measure mean prequential NLL and historical retention AUC as **primary endpoints**; include final forgetting per the PDF, final domain accuracy, BWT, loss/volatility and posterior traces, empirical drift onset, recovery, cumulative Q, predictive calibration and resource counts. The four treatment arms plus rates are the key figure-producing experiment.

**Do not pool the different methods' model RNG states** or use event labels during adaptation. This is a one-realization approximation to the PDF's larger confirmatory matrix, with strong severity only.

### 33–38 — Proposed detection and persistence (6 jobs)

| Job | Policy | Research comparison |
|---|---|---|
| **33** `d_passive_full` | M2: full detector, original BGD Q=0 | Detector-only overhead/causal evidence |
| **34** `d_surprise_immediate` | M4: surprise-only, instantaneous, global Q | Immediate overreaction |
| **35** `d_surprise_persistent` | Surprise-only persistent global Q | Isolate persistence |
| **36** `d_instant_full` | All three signals, instantaneous global Q | Isolate persistence from signal composition |
| **37** `d_no_kl` | Selective Q, weighted surprise/gradient only | Importance of lagged posterior KL |
| **38** `d_no_gradient` | Selective Q, weighted surprise/KL only | Importance of gradient conflict |

All six use R200 strong severity. Variant weights are nonnegative and normalized to one; they are frozen before any adaptation comparison. Passive calibrations and safety audits are performed from separate stationary sources. **New active closed-loop audits for each alternative policy are NOT in these 67 jobs.** Their reported findings are exploratory, and any stronger safety or H2 causal claim requires that additional work.

### 39–42 — Essential mechanism sensitivity (4 jobs)

**39** `g_floor_zero`: original selective Q policy at R200 with `g_min=0` (no plasticity floor).

**40** `g_floor_large`: same with `g_min=0.2`, versus core default 0.05.

**41** `g_alpha_half`: selective Q with `alpha=0.0005`.

**42** `g_alpha_double`: selective Q with `alpha=0.002`.

These test whether uncertainty-gating and process-Q magnitude matter, not whether an exhaustively searched alternative gate is best. Core M5 global versus M6 selective already tests removal of parameter selectivity. **The four new conditions are not matched-Q treatment strengths** and must be reported as sensitivity curves.

### 43–50 — Controlled drift factors (8 jobs)

**43** `f_gaussian_R0_mag0p5`: abrupt Gaussian, small shift scale 0.5.

**44** `f_gaussian_R0_mag4p0`: abrupt Gaussian, large shift scale 4.

**45** `f_gaussian_R800_mag0p5`: slow Gaussian, small shift scale 0.5.

**46** `f_gaussian_R800_mag4p0`: slow Gaussian, large shift scale 4.

These four BGD-only synthetic experiments provide a minimal **rate × magnitude** orthogonal control, with analytic known shift and without the adaptive algorithm confounding BGD behavior.

**47** `f_fixedH_R0`: fixed stable dwell H=2000, R0, total 10,000 calls.

**48** `f_fixedH_R800`: fixed H=2000, R800, total 13,200 calls. This deliberately changes total exposure and is never pooled with exposure-balanced results.

**49** `f_ramp_cosine`: R800, cosine interpolation, otherwise BGD.

**50** `f_ramp_power4`: R800, symmetric power-4 interpolation, otherwise BGD. The R800 linear main BGD job supplies the reference.

### 51–61 — Transient robustness and recurrence (11 jobs)

**51–56** `t_pulse{10,50,200}_{none,proposal_selective}`: three separate pulse lengths, each compared between BGD Q=0 and proposed selective VG-BGD. Respect within-event recovery windows; preserve right censoring and do not borrow recovery from future episodes.

**57** `t_pulse10_immediate`: surprise-only instantaneous global diffusion for a ten-update pulse.

**58** `t_pulse200_immediate`: same for 200 updates. Comparison to the persistent selective policy is **not a pure causal persistence contrast** because global versus selective Q also changes. Use group 33–38 to isolate the detector distinction.

**59** `t_ABA_none`: controlled A-B-A return, stable holds (2000, 1000, 2000), R200 transitions, original BGD.

**60** `t_ABA_proposal_selective`: identical return sequence with VG-BGD.

**61** `t_stationary_chunks`: repeated source-sampler resets with no environmental distribution change, active selective VG-BGD. Tests false alarm and Q overreaction in a negative control.

### 62–67 — Cross-domain and external-method **feasibility**, not scientific parity (6 jobs)

**62** `x_rotated_none`: Rotated MNIST original BGD.

**63** `x_rotated_selective`: Rotated MNIST with **legacy EMA-based** selective diffusion (NOT proposed three-signal VG-BGD).

**64** `x_cifar10_none`: CIFAR-10 appearance-drift original no-Q Bayesian learner with CNN.

**65** `x_cifar10_selective`: same dataset with **legacy EMA-based** selective diffusion (NOT three-signal VG-BGD).

**66** `x_foo_vb_pilot`: author-inspired matrix FOO-VB implementation and its configured short independent pilot.

**67** `x_vbs_pilot`: source-informed neural VBS implementation and its configured short independent pilot, with checkpoint and held-out replay audit.

These experiments are only **integration and feasibility checks**. The current repository does not provide proposal-exact, separately calibrated three-signal VG-BGD in both external image regimes nor published-author-faithful, matched-compute FOO-VB and VBS 20,000-update comparisons in this suite. Claiming they establish algorithmic superiority would be misleading.

## Figures, outputs and acceptance

Produce the following after all completed runs are validated (figure generation is analysis, **not additional training runs**):

- **H1:** prequential NLL, old-domain retention AUC and posterior plasticity versus R for unmodified BGD, with the Gaussian magnitude, fixed-H and ramp-shape controls separately shown.
- **H2:** stationary false alarms, persistence/latency, detection rate proxy, and both leave-one-signal-out experiments. Identify which comparisons are passive/uncertified.
- **H3:** four-core-method adaptation/retention Pareto plots and Q/uncertainty trajectories at each R. Include both mean added Q and compute cost.
- **H4:** transient damage, bounded within-event recovery, recurrence and stationary chunks.
- **Failures:** report incomplete jobs, false alarms, Q overactivation, worse old-domain retention, and external method failures rather than dropping results.

The existing CLI independently validates checkpoints, source/model/dataset SHA identities and complete prequential/evaluator traces. Launching is sequential by default, so a single V100 is used without oversubscription. Existing checkpoints are resumed/reused only if matching.

## Outstanding promised work outside the first 67

The PDF also promises **at least five scientific seeds** and paired confidence intervals, multiple severity levels, corrupted-label negative controls, A-B-C-A recurrence, calibrated proposal VG-BGD on Rotated MNIST/CIFAR-10, external Bayesian comparison fidelity, and matched-compute evaluation. These are **not** silently claimed to be covered. They require an explicit second preregistered campaign if a publication-level version of all promises is required.

**Equation (12) KL fidelity:** this follow-up commit changes `DiagonalBGD.kl_from(old)` to compute **KL(q_current || q_previous)**. This fixes the direction of the causally lagged posterior-motion detector input and is independently tested using an analytic one-parameter Gaussian example. The original author's BGD optimization step is not changed.

## Automatic scientific-results compilation

After job 67 completes and passes its independent validator, the launcher invokes `python scripts/analyze_essential_67.py`. This revalidates **all 67 actual training runs** before writing `results/essential_67_b512/analysis/all_67_validated.csv`, `primary_20.csv`, `primary_paired_deltas.csv`, `primary_nll.png/.svg`, `primary_retention_auc.png/.svg`, and `report.json`. Negative outcomes and missing results cannot be silently excluded; any absent or invalid run aborts the entire report. The paired differences are strictly descriptive comparisons for one fixed environment, **not** hypothesis tests or confidence intervals.
