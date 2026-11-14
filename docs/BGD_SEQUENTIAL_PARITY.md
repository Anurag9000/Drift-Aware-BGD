# Original BGD checkpoint integrity and sequential author-source numerical parity

This repository now has two complementary, source-preserving controls:

**1. Fail-before-mutation posterior checkpoint loading.** The independent
diagonal BGD and pinned original-author BGD adapter share a checkpoint
schema covering posterior mean/std, initialized variances, MC gradient
and gradient-times-noise accumulators, final-gradient telemetry and
all BGD counters. Checkpoints are returned as isolated tensor snapshots
rather than live mutable aliases.

Before replacing any live parameter or optimizer tensor, the loader
verifies the *whole* state: exact field/parameter names, tensor shapes
and dtypes, finite values, strictly positive standard deviations
and initial variances, bounded Monte Carlo count, and finite
nonnegative diffusion accounting. If ANY check fails, the old
posterior and model weights remain unchanged. The original BGD adapter
rebinds the upstream optimizer's accumulator/storage aliases only
after the validated state has been restored.

These checks harden implementation resume; they do not make
`torch.load` on untrusted pickle safe. Only trust checkpoint files
from verified experiments or explicitly allowlisted sources.

**2. Repeated-step comparison with the unmodified pinned original author.**

```bash
# Fast small-network regression, no external dataset, CPU-compatible.
python -m drift_aware_bgd audit-bgd-parity \
 --backbone toy --seed 43 --updates 8 --mc-samples 3 \
 --batch-size 7 --atol 2e-6 --rtol 2e-5 \
 --output results/parity/original_bgd_toy.json

# Pinned 1024-200-200-10 original author architecture.
python -m drift_aware_bgd audit-bgd-parity \
 --backbone original_mnist_mlp --seed 43 --updates 5 \
 --mc-samples 2 --batch-size 16 \
 --output results/parity/original_bgd_mlp.json
```

The evaluator first loads the exact upstream Git blob through
`OriginalBGDAdapter`. It creates one shared deterministic initial
network, deep-copies it, and supplies identical synthetic minibatches,
class labels and private MC perturbation generators to:

- The repository's independently implemented stable diagonal BGD.
- The unmodified pinned author BGD algorithm through the source adapter.

It also executes null process diffusion on both algorithms before
each update and confirms that both inject exactly zero variance.

After each MC-integrated update, every trainable tensor's posterior
mean, standard deviation and last gradient are compared elementwise
using explicit `atol` and `rtol`. The JSON report records the
absolute/relative discrepancies and pass flags for every step and
tensor, exact source fingerprint, seed, architecture, batch size,
update count, MC samples, and whether any tolerance failed. The command
always writes a **create-only** report and exits unsuccessfully if
any comparison fails. It never silently relaxes tolerances.

The test suite covers multiple MC counts and repeated toy training,
a short pinned original-MLP audit, isolated checkpoint snapshots,
and corruption rejection without any partial state changes.

## Publication and fidelity boundary

Passing this audit would establish close source-aligned **local
numerical update parity** under explicitly controlled minibatches.
It does not establish exact historical end-to-end sampler parity,
original-paper train/test accuracy, author experiment hyperparameter
equivalence, identical hardware rounding behavior or publication
readiness. Those need separate full source-backed replication and
hardware experiments.

In this conversation, this code has been committed, but checkout-wide
tests and these parity CLI runs have NOT yet been observed passing.

## Independent analytic golden-equation controls

The `tests/test_bgd_golden_equations.py` suite adds closed-form checks
that do not depend on the pinned author optimizer agreeing with our
implementation:

- Original BGD mean update `mu_new=mu-eta*sigma^2*E[g]`.
- Stable standard-deviation update
  `sigma_new=sigma*exp(-asinh(sigma*E[g*eps]/2))`.
- Consistent averaged MC gradient accumulators and reset semantics.
- Preservation of finite, strictly positive posterior variance under
  very large positive/negative gradient covariance.
- Exact proposal-selective injection
  `Q_i=sigma0_i^2*min(q_max,alpha*V*clip(sigma_i^2/sigma0_i^2,g_min,1))`.
- `q_max` caps **added** variance, not the already-existing posterior
  variance; BGD variance is never silently shrunk by a proposal cap.
- Exact Q=0 behavior for disabled diffusion and zero detector volatility.

These are mathematical unit checks. They are not trained research
results or a replacement for pinned-original source parity.
