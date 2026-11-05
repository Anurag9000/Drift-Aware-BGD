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

### Deferred experiments

Original-paper continuous beta-sampler replication, continuous geometric trajectories, rapid recurrence, transient pulse changes, old-domain adaptation-time reference trajectories, full SGD/Adam and FOO-VB baselines, fixed-compute matching, mixed-effects statistical testing and cross-dataset CIFAR drift are not yet complete. Do not mark them as executed.
