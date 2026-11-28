# Trace-only v5 primary figures

These figures summarize the 12 primary cells in `bc_fresh_b512_original_sum_v5_stable_mean` (B=512, one seed). They use prequential, evaluation, and independently recomputed metric traces. They do not replay model checkpoints: the 12 final training checkpoints are missing.

The filenames are descriptive: prequential NLL/accuracy, per-domain accuracy, detector/Q trajectories, and adaptation-retention Pareto comparison. The trajectory figure contains only scalar traces present in JSONL. Null gradient-conflict values remain missing. Cumulative mean Q is the sum of the logged scalar mean Q per update; it is not a parameterwise or layerwise budget measure.

Source revision and hashes for all inputs are in `manifest.json`. The same source fingerprint is printed in each plot title. This B512 campaign is not the registered B128 proposal factorial and does not establish a statistical result.
