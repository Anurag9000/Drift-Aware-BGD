# Implementation and verification ledger

States are deliberately separated: CODED, VERIFIED, EXECUTED. A file existing in main does not imply a real-data result.

| Feature | Implementation state | Verification state |
|---|---|---|
| Config validation and immutable job fingerprints | Coded | Unit tests written |
| Original BGD mean/std equation structure | Coded | Numerical tests written; reference reproduction pending |
| Shared-output 200/200 MNIST MLP | Coded | Synthetic tests written |
| Exact five-domain balanced linear/cosine/power rates | Coded | Unit tests written |
| MNIST download, 55k/5k split and transformations | Coded | Real-data execution pending |
| Synthetic end-to-end dataset | Coded | CI job required |
| Causal prequential prediction and NLL | Coded | Unit and end-to-end tests written |
| Predictive-surprise multi-timescale detector | Coded | Synthetic tests written |
| Previous-gradient conflict ablation | Coded | Dedicated ablation pending |
| Page-Hinkley and River ADWIN adapters | Coded | Benchmark study pending |
| Original, constant, uniform, selective, oracle BGD variants | Coded | Numerical tests written |
| Atomic checkpoint and deterministic resume | Coded | End-to-end test written |
| Forgetting, BWT, retention AUC, ECE and detection scores | Coded | Unit tests written |
| Plan/execute/validate/aggregate/plot pipeline | Coded | Full pipeline execution pending |
| Scientific main 300-job registry | Coded | Main experiments not executed |
| Original-paper sampler and exact empirical reproduction | NOT COMPLETE | Required |
| Continuous geometric drift, recurrence, transient pulses | NOT COMPLETE | Required |
| Classical SGD/Adam baseline adapters | NOT COMPLETE | Required |
| FOO-VB faithful baseline | NOT COMPLETE | Required |
| Li et al. 2021 Bayesian shift baseline | NOT COMPLETE | Required |
| Adaptation time with censored target reference | NOT COMPLETE | Required |
| Multiseed statistical significance and Pareto analysis | NOT COMPLETE | Required |
| Full CUDA run and numerical stress verification | NOT EXECUTED | Required |

No scientific claim of improved accuracy, calibration or forgetting can be made before valid paired real-data runs.

Additional implemented planning: explicit SGD/Adam controls, Monte Carlo sample-count sweeps, fixed-example-exposure batch-size sweeps, and stress scenario registries. These are planned jobs only; no numerical advantage is claimed.

Independent evaluator-only stationary reference calibration has now been implemented as an optional CLI workflow. Full reference trainings remain unexecuted; adaptation-delay results are unavailable until their validation targets are produced.
