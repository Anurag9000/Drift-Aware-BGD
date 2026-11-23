# B/C campaign diagnostics (not scientific campaign evidence)

These runs are troubleshooting artifacts and are excluded from every frozen B/C plan and analysis.

- `v4_boundary_eta025_branch`: forked from the failed v4 `drift_fit_R0` checkpoint at step 12,000 and changed `mean_eta` to 0.25; it failed at step 12,009.
- `v4_boundary_eta01_fixed_resume`: forked from that same v4 checkpoint (which had been trained with `mean_eta=1` through step 12,000), then used `mean_eta=0.1` for the remaining 8,000 steps. It completed and stayed finite, but it is a mixed-hyperparameter checkpoint fork, not a clean run.
- `v4_boundary_eta01_branch`: an earlier resume attempt that exposed the CUDA checkpoint RNG/device bug; it is retained as troubleshooting evidence.

Only runs under `bc_fresh_b512_original_sum_v5_stable_mean/runs/` belong to the fresh v5 campaign.
