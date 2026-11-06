# Frozen research methodology (initial specification)

## RQ1: rate and magnitude

The primary model is MNIST 32x32 -> MLP 200 -> MLP 200 -> ten shared outputs. Five endpoint domains are created with fixed permutations of increasing severity. The learner never receives source-domain annotations.

Total 20,000 online updates, batch size 128, 2,560,000 stream image presentations. Exact per-domain exposure is 512,000 examples. Transition durations R=0,50,200,800,3200; symmetric linear/cosine/logistic-power ramps. Five seed values: 41–45. Severity: mild (10% coordinates permuted), medium (40%), strong (all). Control mean-update eta, initialization, architecture, Monte Carlo counts and sample stream hashes.

A schedule with a short transition compensates using longer pure-task holds; middle tasks receive two transition exposures. This design controls per-domain total exposure, unlike naive fixed-hold gradual streams.

## RQ2: task-free detection

Predict the incoming labels before learning; then evaluate surprise against a stationary-normalized reference. Fast and persistent exponentially filtered excess surprises yield a bounded volatility indicator. Optional gradient-conflict evidence can only be used on later updates. Posterior KL is logged, not used to trigger its own diffusion.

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
