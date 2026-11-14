# Four exploratory selective-variance gates

The frozen `proposal_selective` equation and implementation remain intact:

```
ratio_i = clip(sigma_i^2/sigma_i0^2,0,1)
gate_i = clip(ratio_i,min_gate,1)
Q_i = sigma_i0^2 * min(qmax,strength * volatility * gate_i)
```

Four additional **experimental** modes share this process-variance
injection order but change only the gate:

- `proposal_gate_power`: `clip(ratio_i**exponent,min_gate,1)`
- `proposal_gate_inverse`: `clip(1-ratio_i,min_gate,1)`, a negative
  control restoring more variance to already contracted parameters
- `proposal_gate_threshold`: 1 if ratio >= gate_threshold, else min_gate
- `proposal_gate_tensorwise`: a uniform per-named-parameter-tensor gate
  obtained from that tensor's mean ratio, bounded by min_gate and 1

`proposal_gate_tensorwise` is tensorwise, not a claim of layer grouping
across separate weight and bias tensors. The inverse gate is a deliberately
different allocation hypothesis, not a supposed improvement.

All controls require a causal enabled detector and separately controlled
validation budgets. Comparisons at equal `strength` are NOT necessarily
equal in actual injected process variance; source-derived matched-Q
calibration must be used for budget-controlled causal claims.

No changes to the original BGD mean or standard-deviation update equations
were made. All gates are code implementations, not empirical evidence.
