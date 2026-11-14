# Instantaneous versus persistent online drift evidence

The frozen primary three-signal CUSUM continues to accumulate
`C_t=max(0,C_{t-1}+e_t-kappa)` (bounded by `cusum_max`).

The new optional `cusum_instantaneous=True` setting replaces this with
`C_t=max(0,e_t-kappa)`, using the exact same calibrated signal
normalizers and volatility mapping, but NO evidence memory. It is a
separately named ablation for investigating H4: persistent accumulation
versus reactions to isolated predictive surprise spikes.

Default is False, preserving the primary reference algorithm.

**Do not reuse** thresholds or stationary false-alarm certification from
the persistent detector for the instantaneous variant. The frozen
`proposal_calibration.signal_policy` now includes this boolean, so
the variants have distinct calibration identities. Each requires new
validation-only stationary threshold selection and independent no-retuning
audits before controlled scientific comparison.

## Independent source planning

Generate identical-seed stationary validation source runs with two distinct
temporal evidence policies:

```bash
python -m drift_aware_bgd plan-persistence-calibration \
  --config configs/proposal_stationary_calibration.json \
  --stage threshold --variants persistent,instantaneous \
  --plan-path results/plans/persistence_threshold.jsonl
```

Separate normalizer, threshold and passive-audit plans use the existing
reserved seed roles. After source runs are executed on hardware, fit
thresholds independently with `calibrate-cusum` and audit each policy
separately with `audit-cusum`. The planner does NOT fit thresholds or
declare a policy safe; active closed-loop audits remain additional
requirements for detector-controlled diffusion.
