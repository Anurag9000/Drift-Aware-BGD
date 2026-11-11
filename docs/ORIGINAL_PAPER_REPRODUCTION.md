# Original-paper continuous Permuted-MNIST emulation

Official parameters: 10 domains, 200 virtual epochs, 469 minibatches each, batch 128, 10 training MC samples, 10 prediction MC samples, std_init=0.06, mean_eta=1, beta=4, seeds 2019.

The source-original modern configuration is `configs/original_paper_continuous_10domain.json`. The full 60,000 original MNIST training examples are used because validation_size=0; the official 10,000-example test set is held for evaluation.

Original paper-profile permutations now use `random.Random(permute_seed)` with a fresh `random.shuffle(list(range(1024)))` for each subsequent domain, exactly matching original `main.py` generation while leaving global RNG state unchanged. Controlled experiments keep their Torch-domain transformation procedure.

**Still distinct from the full 2019 executable:** Legacy ContinuousMultinomialSampler draws tasks with a historical categorical RNG, uses NumPy random permutations for per-domain examples, and does not use independent Torch stream generators. The old trainer has five inference modes and a different evaluation cadence. This modern source-backed run supports only the modern reference posterior-predictive evaluator; the output cannot be called historical bitwise or empirical reproduction without a separate completed comparison.

Run `bash scripts/run_original_paper_reference.sh cuda` on a CUDA machine after passing the unit and synthetic integration gates. Running the script is expensive; it represents a 93,800-minibatch research experiment, not a smoke test.

## Optional original NumPy within-domain sampling

For the pinned historical run, paper_sampler_backend=legacy_numpy now draws a new full NumPy RandomState(MT19937) permutation for every domain with positive nominal probability on every minibatch, including a zero realized count, exactly matching that branch of the original authors' ContinuousMultinomialSampler. The private RandomState is checkpointed and restored. This does NOT imply byte-for-byte historical sampling: the original task assignments used a globally seeded 2019 PyTorch Categorical distribution, whereas the modern stream uses a separately seeded torch.multinomial generator; PyTorch-1.0 internals and worker scheduling may also differ. The default torch backend and exposure-balanced research streams are preserved.
