# Historical experiment ledger

All paths below are MtechDEServer results. Statuses distinguish a directory, a completed manifest, a current integrity pass, and a scientific conclusion.

| Root | Frozen plan | Present planned run directories | Current evidence |
|---|---:|---:|---|
| bc_fresh_b512_original_sum_v2 | 38 | 1 | One normalizer attempt failed; 37 plan jobs not launched |
| bc_fresh_b512_original_sum_v2_kl64 | 38 | 1 | One run artifact only; campaign incomplete |
| bc_fresh_b512_original_sum_v2_stable | 38 | 1 | One run artifact only; campaign incomplete |
| bc_fresh_b512_original_sum_v3_batchmatched | 38 | 1 | One run artifact only; campaign incomplete |
| bc_fresh_b512_original_sum_v4_batchstable | 38 | 7 | Six completed manifests/summaries and one failed attempt; 31 jobs absent |
| bc_fresh_b512_original_sum_v5_stable_mean | 38 | 38 plus 26 extras | 63 completed summaries/manifests and one failed extra; all 12 primary cells exist |
| essential_67_b512 | 67 | 66 planned names plus 54 extra directories | 119 completed summaries/manifests; x_vbs_pilot missing; no run checkpoints located |

The old essential_67 root also contains a failed_attempts container counted among extra directories. The 67 jobs are a single research realization, not a seed sweep. Prior user instruction prohibits rerunning that old suite.

## v5 primary checks

The current validator checked all 12 primary runs. Each returned exactly one problem: the attested training_checkpoint.pt is missing. Source fingerprints match current code. Trace hashes, metric recomputation, schedule truth, source exposure, temporal Q reconstruction, adaptation targets, and summary consistency did not produce other errors. A trace-only reassessment is saved under results/research_recovery/v5_trace_only_primary_20261124.json and CSV. This does not restore checkpoints or claim exact training replay.

The 26 extra v5 directories are supplemental calibration, validation, and failed-attempt artifacts. They must not be counted as 38 planned jobs. The v5 plan status command reports all 38 planned job artifacts complete, but that status is weaker than current full validation because checkpoint files are absent.

## Source-first program

No results/plans/proposal.jsonl or proposal calibration outputs existed at the start of this work. The formal pipeline verify stage passes. B128 calibration ran and failed at the independent seed-9707 stationary audit; it is not a passing calibration. Follow-up eta/initial-scale diagnostics are separate exploratory runs and do not alter the gate. The 300-job primary was not launched.
