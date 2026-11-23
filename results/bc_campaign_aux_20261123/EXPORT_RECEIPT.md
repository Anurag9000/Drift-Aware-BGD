# B/C campaign archive transfer receipt

- Source: `anurag24092@192.168.3.30:/home/anurag24092/Projects/Drift-Aware-BGD` (MtechDEServer1).
- Source checkout commit: `6779b37`; the source worktree was dirty, and run manifests preserve the campaign source fingerprint.
- Included: every `results/bc_*` result root present at transfer time (v2, v2-stable, v2-kl64, v3, v4, v5-stable-mean, and diagnostics), seven `bc_fresh_b512*.log` campaign logs, and `evidence/primary_parallel_final_20261120.log`.
- Transfer used rsync checksum comparison without deletion. Destinations were confirmed absent before transfer.
- Excluded: all checkpoint extensions (`.pt`, `.pth`, `.ckpt`); source inventory contained 85 `.pt` files totaling 1,151,399,928 bytes.
- The old `essential_67` result tree was not part of this B/C export.
- The final completed campaign is `bc_fresh_b512_original_sum_v5_stable_mean`; failed/superseded roots remain alongside it.
