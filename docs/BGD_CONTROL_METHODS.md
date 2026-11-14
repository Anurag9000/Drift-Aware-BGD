# Plain BGD versus passive detector-only controls

The source BGD posterior update is unchanged. Separately paired methods:

- `bgd_plain`: detector.mode=off, enabled=False and diffusion.mode=none.
  The detector consumes no gradient-change or posterior-KL evidence. Periodic
  evaluation and prequential prediction still occur, so this is NOT
  inference-free BGD.
- `bgd_passive_ema`: enabled EMA detector, no process noise.
- `bgd_passive_cusum`: enabled fully calibrated/independently audited
  proposal CUSUM, no process noise. Frozen calibration evidence is required.

Plans share model, stream and transformation seeds across methods, with
distinct output paths. The training losses, labels, output head and
source-original BGD update are identical under matched random streams.

```bash
python -m drift_aware_bgd plan-bgd-controls \
  --config configs/reference.json --methods bgd_plain,bgd_passive_ema \
  --seeds 901,902 --plan-path results/plans/bgd_controls.jsonl
```

This creates plan files; it does not execute GPU experiments. Existing
disabled-CUSUM calibration-source runs are NOT converted to null-detector
runs, because they deliberately record KL/gradient diagnostic evidence.
