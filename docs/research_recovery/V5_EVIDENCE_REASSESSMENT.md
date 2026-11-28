# B/C v5 trace evidence reassessment

Campaign: results/bc_fresh_b512_original_sum_v5_stable_mean. Plan schema bc-fresh-b512-sum-v5-stable-mean, 38 jobs, B=512, source-original summed-loss BGD, 20,000 updates, one research seed 902. Plan source fingerprint matches current source: 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa.

## Independent validation

All 12 primary runs pass every current validator check except final checkpoint file availability. The manifests contain checkpoint SHA256 and length attestations; training_checkpoint.pt is absent for all 12. Therefore status is trace-validated, checkpoint-replay unavailable. Trace hashes and summary-to-trace recomputations pass. A search found no matching checkpoint elsewhere in searched server locations.

The trace-only reassessment is saved at results/research_recovery/v5_trace_only_primary_20261124.json and CSV. Its primary values match the saved verdict exactly.

| R | Original NLL | Selective NLL | NLL delta | Original retention AUC | Selective retention AUC | Retention delta | Original Eq20 forgetting | Selective Eq20 forgetting | Practical criterion |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.28005 | 0.18748 | -0.09256 | 0.93088 | 0.88967 | -0.04120 | 0.02925 | 0.16875 | fails |
| 200 | 0.28037 | 0.18568 | -0.09469 | 0.92992 | 0.88098 | -0.04894 | 0.03450 | 0.18575 | fails |
| 3200 | 0.28055 | 0.17265 | -0.10790 | 0.93727 | 0.91398 | -0.02329 | 0.02500 | 0.13300 | fails |

The constant and global Q amounts are approximately matched to selective Q: constant/selective ratios 1.0031, 0.9780, 0.9949; global/selective ratios 1.0371, 1.0354, 1.0238 at R=0,200,3200 respectively. This matches mean cumulative injected Q, not its temporal or parameter trajectory.

## Interpretation

V5 shows a one-seed descriptive adaptation-retention tradeoff: selective Q improves prequential NLL over no Q but causes a larger historical-retention loss than the predeclared one-percentage-point margin. The result does not support a practical go decision and does not establish statistical superiority. It does not prove why retention falls. Checkpoint loss further limits reproducibility.

## Saved descriptive figures

Trace-only figures for the 12 primary B512 v5 runs are under `results/research_recovery/v5_trace_figures_20261124_v2/`; the input trace hashes and exact source identity are recorded in its `manifest.json`. The plotting program is `scripts/research_recovery/plot_v5_trace_only.py`.

The figure set covers prequential NLL/accuracy, per-domain accuracy trajectories, CUSUM persistence, detector volatility, scalar posterior KL, logged gradient conflict, mean injected Q, cumulative mean Q, and the NLL-retention-AUC comparison. Curves are labeled as one-seed, trace-only evidence; no checkpoint replay is possible. Null gradient-conflict entries remain gaps. The cumulative Q plot sums the logged mean per-parameter Q trace and must not be interpreted as a parameterwise or layerwise allocation.

Not recoverable from these artifacts: per-parameter cumulative Q, Q by layer, parameterwise variance/gate trajectories through time, and checkpoint-based counterfactual replay. Do not infer those diagnostics from scalar summaries or final summary quantiles.
