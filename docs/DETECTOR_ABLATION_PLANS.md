# Seven signal-subset CUSUM calibrations

The main three-signal CUSUM is unchanged. The following independent
experimental signal weights are planned:

- surprise: (1,0,0)
- posterior_kl: (0,1,0)
- gradient: (0,0,1)
- surprise_kl: (0.5,0.5,0)
- surprise_gradient: (0.5,0,0.5)
- kl_gradient: (0,0.5,0.5)
- full: (0.5,0.25,0.25)

`plan-detector-calibration` writes ORIGINAL-SOURCE-BGD stationary run
manifests with diffusion disabled. Use independent source seeds by role:

- normalizer: 9701
- threshold: 9703–9705
- passive_audit: 9706–9707

Each variant must later be processed separately by existing
`calibrate-cusum` and `audit-cusum` commands. Do not reuse a full-model
CUSUM threshold for a surprise-only or KL-only detector, and do not treat
planned calibration jobs as passed stationary audits.

Example:

```bash
python -m drift_aware_bgd plan-detector-calibration \
 --config configs/proposal_stationary_calibration.json \
 --stage threshold --variants surprise,full \
 --plan-path results/plans/cusum_threshold_variants.jsonl
```

This is planning only, not a completed calibrated detector or evidence of a
scientific benefit.
