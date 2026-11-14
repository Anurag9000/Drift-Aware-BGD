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
