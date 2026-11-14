# Static resource estimates used by plan preflight

For the built-in MLP and small CNN, the planner calculates the exact
architecture-level nominal number of trainable elements.

For diagonal BGD, a conservative FP32 state lower bound includes model
weights plus posterior mean and standard deviation, excluding gradients,
accumulators, activations and allocator fragmentation.

For full matrix-normal FOO-VB on an MLP, the planner counts the
Kronecker covariance factors for each linear layer:
`A:(input_features+1)^2` and `B:(output_features)^2`.
This excludes additional work matrices, solve buffers, MC samples and
activations. It is a LOWER BOUND, not a reliable GPU memory prediction.

Use `python -m drift_aware_bgd preflight-plan` to obtain these fields
without training. The absence of a static estimate does not imply a method
is performant or numerically feasible; actual device measurements and
matrix conditioning checks are required later.
