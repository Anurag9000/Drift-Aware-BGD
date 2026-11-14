# Matrix FOO-VB feasibility before posterior allocation

Experimental matrix-normal FOO-VB requires trainable `nn.Linear`
weight and bias pairs and no unsupported trainable parameters, such
as convolution kernels. The new `foo_vb_feasibility.py` validates the
entire model BEFORE full square Kronecker factors are constructed.

For layer with output width m and input width n:

- factor A is (n+1)x(n+1), bias augmented;
- factor B is m x m;
- dense factor element count is (n+1)^2+m^2;
- a coarse cubic-solve workload proxy is (n+1)^3+m^3.

The implementation rejects factor dimensions above 2048 or aggregate
factor elements above 8 million. These are safety limits, not measured
run-time cutoffs. They preserve the supported 1024-feature MNIST MLP
path while preventing an accidental 3072-input CIFAR MLP from
allocating and repeatedly solving a 3073-square matrix.

The optimizer still performs its separate original-inspired matrix
fixed-point update. This guard alone is NOT author-experiment parity,
nor does it establish equal compute against diagonal BGD or VBS.
The static resource preflight also reports factor size; the runtime
guard provides an additional fail-before-allocation check.

To inspect a model programmatically:

```python
from drift_aware_bgd.foo_vb_feasibility import assess_foo_vb_model
report = assess_foo_vb_model(model)
print(report)
```

Any override of these boundaries should be a new explicit, audited
scientific configuration rather than an unrecorded environment variable.
