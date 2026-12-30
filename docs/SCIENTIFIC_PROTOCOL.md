# Frozen research methodology (initial specification)

## RQ1: rate and magnitude

The primary model is MNIST 32x32 -> MLP 200 -> MLP 200 -> ten shared outputs. Five endpoint domains are created with fixed permutations of increasing severity. The learner never receives source-domain annotations.

Total 20,000 online updates, batch size 128, 2,560,000 stream image presentations. Exact per-domain exposure is 512,000 examples. Transition durations R=0,50,200,800,3200; symmetric linear/cosine/logistic-power ramps. Five seed values: 41–45. Severity: mild (10% coordinates permuted), medium (40%), strong (all). Control mean-update eta, initialization, architecture, Monte Carlo counts and sample stream hashes.

A schedule with a short transition compensates using longer pure-task holds; middle tasks receive two transition exposures. This design controls per-domain total exposure, unlike naive fixed-hold gradual streams.

## RQ2: task-free detection

Predict the incoming labels before learning; then evaluate surprise against a stationary-normalized reference. Fast and persistent exponentially filtered excess surprises yield a bounded volatility indicator. Optional gradient-conflict evidence can only be used on later updates. The EMA detector only logs posterior KL. The proposal three-signal CUSUM uses the previous step's posterior KL, never that of the update it is about to gate.

Compare passive volatility, Page-Hinkley and faithful River ADWIN using an immutable prequential-loss trace. After alarms are fixed, the evaluator measures delay, precision, recall and false-alarm frequency using hidden transition annotations.

## RQ3 and RQ4: adaptive uncertainty

Uniform diffusion adds kappa * volatility * initial_parameter_variance before the ordinary BGD update. Selective diffusion gates this addition by a normalized current-to-initial posterior-variance ratio with a minimum plasticity floor. A cap limits only **added predictive-prior variance**, not the original BGD equation. Compare original BGD, constant diffusion, uniform and selective gating. Test predictive NLL AND retention.

## Leakage contract

- No hidden phase/transition metadata enters the learner.
- No dynamically created task head or class-specific output mask.
- Labels are visible only after pre-update prediction.
- Oracle schedule modes are separately labeled, never treated as task-free.
- All official test examples are evaluation-only and never determine tuning.
- Initial training/validation/test partitions are disjoint by base-image identity.

## Expected independent analyses

Detector performance, uncertainty distributions, old-domain accuracy curves, forgetting, backward transfer, retention AUC, confidence calibration, and full compute accounting.

### Updated implementation and evidence boundaries

Original-paper continuous multinomial probability profiles, continuous geometric rotation, recurrence, pulses, frequent switching, stationary same-distribution chunks, SGD/Adam controls, and adaptation reference calibration now have source-level implementations. These were NOT executed or verified as scientific experiments. Matching an original probability curve does not automatically reproduce every detail of the original published sampler.

The evaluator-only nominal rate is 0.5 times the L1 change in latent generating-source probabilities for discrete mixtures. For continuous rotation the unit is normalized absolute angular change per minibatch. Neither quantity should be misrepresented as population total variation between observed image distributions.

For recurrence, old-domain references are anchored at the end of the first stable visit; recovery on a later visit is measured separately. Same-distribution sampler chunk restarts are a no-drift false-alarm control.

Still outstanding: exact published BGD reproduction, fully faithful FOO-VB and other Bayesian drift-adaptation baselines, matched compute, multi-seed significance and CIFAR cross-domain evaluation.

### Published sampler fidelity details

With `scenario=paper_profile`, the probability profiles use the original
BGD `contpermuted_beta=3` default and draw a fresh per-source random
permutation for each minibatch, concatenating source groups as in the
official ContinuousMultinomialSampler. The experimental framework instead
uses its own seeded torch generators and the 55k/5k validation split, so
distributional behavior is substantially aligned but *exact source RNG
and published outcome reproduction* are not established.

## Confirmatory empirical control: detector and process-noise calibration

Frozen-source research runs now use distinct RNG-seeded validation replicates: 9701 for robust normalizers; 9703–9705 for empirical stationary CUSUM threshold fitting (alarm frequency <=1/1000 minibatches and active-time occupancy <=5%); 9706–9707 for an out-of-selection CUSUM replay audit with no retuning; 9702/9710/9711 for matched mean injected-Q budget estimation. Engineering seed 901 and scientific seeds 41–45 are excluded from these calibrations. Every confirmatory proposal job requires the selected detector, passed no-retuning audit, and pooled variance-budget documents, all pinned by SHA256 and source fingerprints. Distinct RNG seeds do not make the benchmark examples physically disjoint; nor do finite stationary audits prove out-of-sample false-alarm guarantees, especially under CUSUM temporal dependence and adaptive posterior feedback. Confirmatory proposal jobs also require the passed closed-loop feedback audit described below.

### CUSUM post-warmup stationary exposure convention

The configured `warmup_steps=200` is now enforced by the learner and replay; no CUSUM evidence or adaptation is accumulated until step 201. Stationary empirical alarm frequencies and false-active fractions use **only post-warmup eligible minibatches** as their denominators. Raw processed steps remain reported separately for reproducibility, and calibration requires each source stream to have strictly positive post-warmup exposure. No hidden task metadata enters this calculation. Source revision changes require refitting all frozen calibrations.

### Closed-loop feedback control

Independent stationary evaluation of the fully adaptive system is separate from passive CUSUM replay because learned posterior variance changes both the prediction distribution and lagged posterior-KL detector input. Source-original VG-BGD is therefore evaluated without changing detector thresholds on seeds 9720 and 9721, after passive detector calibration. The prespecified stationary requirements are alarm frequency <=1 per 1000 eligible minibatches, active occupancy <=0.05, and normalized injected process-variance exposure <=0.05, where the normalization denominator is the **reachable** per-step maximum `std_init² * min(strength, max_added_variance_ratio)`, not the looser process-noise cap alone. All rates exclude detector startup warmup. A failed audit must be reported and stops confirmatory study execution; do not alter thresholds based on audit results. This is an empirical short-run safety gate, not a distribution-free false-alarm guarantee.

## Adaptation/retention semantics and provenance (2026-11-13)

- Environment onset is the zero-based position of the first changed minibatch. Its first completed observation is start+1, so detection at start+1 incurs zero completed-update delay.
- An adaptation event's measurement window ends BEFORE the next transition; no later source can rescue a previously censored event.
- Competence already above the independent reference threshold BEFORE a change is reported as already_at_target, not new adaptation.
- Missing attainment during the event window is right_censored, with follow-up exposure recorded.
- First stable visits define domain acquisition. Historical-task exclusion follows acquisition chronology, not numeric domain ID.
- final_mean_accuracy measures only observed/acquired domains. A separately named all-domain accuracy quantifies zero-shot performance on unobserved generating domains.
- Evaluator-side targets and hidden source identity are never passed into task-free model adaptation.

## Completed-artifact evaluator checks

Training and the validator share a single checkpoint schedule. A completed artifact is rejected for missing/extra scheduled snapshots, nonfinite Brier/ECE/NLL/accuracy, mismatched source exposure, or inconsistent summary and retention values.

## Legacy EMA versus confirmatory proposal CUSUM calibration

The old exploratory calibrate-detector command selects EMA thresholds from online TRAINING-stream prequential NLL. A manifest validation split describes that run's independent PERIODIC EVALUATOR, not the examples underlying training prequential loss. Its artifacts now disclose this explicitly and cannot replace confirmatory proposal three-signal CUSUM calibration/audits. Independent RNG-seeded source replicates do not imply nonoverlapping benchmark image pools.

## Fail-safe split defaults

The Python trainer and ordinary CLI run/ensure-run/plan execution now default to `validation` for periodic evaluator scores. The official untouched 10,000-image MNIST test set is only used when `--eval-split test` is explicitly supplied. Confirmatory primary and historical emulation scripts supply that flag deliberately. This prevents accidental test-set inspection during exploratory tuning.
