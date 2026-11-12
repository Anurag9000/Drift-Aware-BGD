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

## Standalone matrix optimizer, current implementation status

`src/drift_aware_bgd/foo_vb_matrix.py` now contains an independent `MatrixFOOVB` core. It follows the authors' factorized matrix normal posterior and gradient contraction formulas for `nn.Linear` weight/bias pairs, with explicit MC perturbation RNG, matrix fixed-point factor updates and checkpointable M/A/B/accumulators. Its staged operations prevent late-layer failures from producing partial gradient accumulations or half-committed factor updates. `tests/test_foo_vb_matrix.py` compares its contractions directly against the unchanged official FOO-VB utilities, checks fixed-point residuals, and tests tiny differentiable training/resume. This is still an unverified standalone implementation, not an integrated or publishable baseline. In particular, matrix-normal posterior KL is **not claimed** (the standalone `kl_from` explicitly returns None), and BGD-specific prior diffusion is rejected. The major outstanding tasks are real execution of tests in full checkout, original-author end-to-end training parity, full-matrix numerical and computational viability, fair shared dataset/architecture/MC-budget controls, and source-verified held-out experiments.

## Standalone execution entry point

Run `python scripts/smoke_foo_vb_matrix.py --output results/foo_vb_matrix_smoke` to exercise real autograd updates and verify deterministic checkpoint replay on an intentionally tiny CPU network. The source-first `verify` stage and GitHub CI invoke this as a mandatory smoke check. It does not train MNIST or constitute evidence that matrix FOO-VB outperforms any baseline.

## Exact matrix-normal posterior KL (new implementation)

The matrix optimizer now computes the forward-in-time posterior movement KL(q_previous || q_updated) using separable matrix-normal covariance factors. It uses double-precision linear solves and log-determinants, not a dense Kronecker covariance. For each p×n layer, covariance is (AAᵀ)⊗(BBᵀ) and the log-determinant is 2p log|A| + 2n log|B|. Added self-KL, mean displacement, dense Kronecker agreement and singular-factor tests. This provides a correct Bayesian posterior-motion diagnostic for an independent FOO-VB baseline; it does **not** validate an original-author training trajectory or allow BGD diffusion in FOO-VB.

## Integration into the common learning pipeline

FOO-VB is now selectable as `--optimizer foo_vb --method none` for independent exploratory runs. `BGDConfig.foo_alpha` and `foo_eta` define its source-matrix initialization and posterior-mean update. The training loop uses its own Monte Carlo count and maintains frozen metadata identifying `matrix_foo_vb`, not original BGD or point SGD. Shared streams, evaluation, checkpoints, KL and run validator are wired. **This is not a reproduced author benchmark nor a validated compute-matched comparator**: original FOO-VB 28×28 inputs, large source training-MC budget, and matrix-factor costs differ. Scientific confirmatory VG-BGD comparisons remain unchanged.
