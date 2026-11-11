# Original FOO-VB baseline: verified source and integration boundaries

Official authors' source: https://github.com/chenzeno/FOO-VB, MIT-licensed, pinned at 5aa9aaa4ce10705b0ef40a8e52076486c33df854.

## Distinct Bayesian approximation

The source implements a layerwise matrix-normal posterior for an augmented weight matrix of dimension output_neurons by (input_neurons + bias). The sampling rule is W=M+B Phi A^T with covariance (A A^T) Kronecker (B B^T). The full-covariance mean update is M+ = M - eta (B B^T) E[gradient] (A A^T). Both A and B evolve through an implicit fixed-point equation X X^T+V E X^T-V=0.

The original implementation's solve_matrix_equation uses legacy torch.add(v, scalar, matrix) and torch.svd. These calls are incompatible/deprecated in modern PyTorch. Our separate foo_vb_math.py reproduces the mathematical operations using torch.linalg.eigh and torch.linalg.svd (double-precision internals; float32 output by default), and exposes a normalized equation-residual validator.

## Comparison must not mix historical defaults

The source's continuous experiment actually uses unpadded 28x28 MNIST (despite the padded dataset name); Net200 takes 784 inputs. The original BGD reference uses padded 32x32 inputs and a 1024-input shared-head FC2Layers. The FOO-VB source's default train_mc_iters is 2500; the original BGD reference uses 10. The inference/evaluation protocols and normalization constants also differ. Comparing default results without aligning data, architecture, gradient budgets, and evaluations would confound the scientific question.

## What is coded and what is not

Implemented: byte-for-byte upstream snapshot, five-file integrity verifier, full-source fingerprint inclusion, isolated matrix-normal sample/mean-update/fixed-point solver, and mathematical regression tests.

NOT yet implemented: complete modern FOO-VB parameter groups, gradient accumulators E_a/E_b, A/B updates over full sequential minibatches, deterministic checkpointing for all factors, original-author end-to-end numerical trajectory parity, compute-matched experimental settings, or independent GPU scientific baselines.

FOO-VB must remain excluded from validated comparison tables until those requirements are met; its source preservation and mathematical primitives do not constitute a working model pipeline.
