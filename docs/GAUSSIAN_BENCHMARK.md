# Controlled Gaussian joint (x,y) classification

Ten classes share all generating domains:

`x | y,d ~ Normal(separation*e_y + delta_d, std^2 I)`.

The scalar domain translation is
`delta_d[0] = gaussian_shift_scale*severity_fraction*d/(J-1)`,
with severity fractions 0.2, 0.5 and 1 for mild, medium and strong.

For any two generating domains, exact JOINT (x,y) KL is
`||delta_a-delta_b||^2/(2*std^2)` and total variation is
`erf(||delta_a-delta_b||/(2*sqrt(2)*std))`.
These are not exact marginal x-only TV values.

Training uses a deterministic finite Gaussian base pool and the existing
checkpointable queue, so exact formulas refer to the continuous generating
population, not the discrete empirical pool. Train/validation/test pools have
independent seeds and full content fingerprints.

Run the synthetic test with `model.input_dim=stream.gaussian_dim`.
The original 1,024-dimensional MNIST reference remains unchanged.
