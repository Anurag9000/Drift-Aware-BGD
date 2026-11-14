# Geometric rotation truth in balanced and trajectory schedules

`continuous_rotation` and `synthetic_rotation` interpolate geometric
angle per minibatch during the transition even when `scenario=balanced`.
Both therefore use normalized absolute angular change per update as their
evaluator-only rate, never latent source-ID TV. Discrete rotation mixtures
(`rotated`) remain on the latent source-mixture rate convention.

The trajectory schedule is invalid for noncontinuous-rotation data; it
previously produced a mislabeled angular-rate reference.

The original source-first Permuted-MNIST protocol remains unaffected.
The evaluator-only Gaussian population joint-TV fields are also preserved.
