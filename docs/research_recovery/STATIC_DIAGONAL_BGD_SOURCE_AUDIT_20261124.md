# Static audit of the diagonal BGD update

Audit type: source inspection only. No tests or experiments were run for this note.

- Repository HEAD at audit: 730e496.
- Current package-source fingerprint: 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa.
- SHA-256 of current src/drift_aware_bgd/optim.py: b05110e0d16feb3dcaa5066648bde86f5ba2ae138a61f8fb69e038317ff0f1dd.
- optim.py has an uncommitted working-tree diff: yes.

## Findings in optim.py

1. Initialization copies model parameters into the posterior mean, initializes each standard deviation to std_init, and stores the corresponding initial variance.
2. accumulate multiplies mean-reduced per-example batch gradients by batch_size by default, accumulating the summed-data gradient for each Monte Carlo sample and its product with sampled epsilon. step averages these accumulators over the number of Monte Carlo samples.
3. The mean update is mu <- mu - mean_eta * sigma^2 * g, where g is the Monte-Carlo-averaged summed-loss gradient.
4. With z = sigma*h/2, the standard-deviation update uses sigma_new = sigma*exp(-asinh(z)). This is algebraically equivalent to sigma*(sqrt(1+z^2)-z) and avoids direct cancellation for large positive z. The updated model weights are restored to the posterior mean and finite/positive posterior checks run.
5. The non-proposal diffusion path adds variance before the BGD update: v_new = v + strength*level*initial_variance*gate, with a cap that prevents the added diffusion from exceeding the configured variance ceiling and does not reduce existing variance. Selective modes gate by a clipped current-to-initial variance ratio; constant/global modes use unit gates. Proposal-specific modes dispatch to prior_dynamics.py and require separate review.
6. kl_from evaluates the diagonal Gaussian KL(q_current || q_previous) using float64 intermediates. This code is in the uncommitted diff and therefore must be considered when attributing runtime source, even though it is a diagnostic rather than the BGD mean/variance update.

## Limits

This confirms the formulas and execution flow visible in this file only. It does not establish parity with the upstream implementation, verify call-site loss reduction, prove runtime use for every campaign attempt, or substitute for analytical tests. The recorded package fingerprint can be compared with each run manifest and summary; a Git commit hash alone does not capture the dirty source.


## Static training-step and prequential flow review

Read-only source review of training.py and metrics.py at the same package-source fingerprint 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa.

- posterior_predict samples the posterior for each prediction draw, averages class probabilities, and restores model weights to posterior means in a finally block.
- prequential_metrics computes NLL as minus the log of the true-class probability from that averaged predictive distribution. It does not average per-sample log losses. Accuracy and multiclass Brier score use the same pre-update probabilities.
- train_run obtains the current batch, predicts and records prequential scores before detector observation, diffusion, or the BGD update. The labels are passed into the prediction metric only after probabilities have been produced.
- The detector receives current prequential surprise. Previous posterior KL and gradient conflict are read from detector state before the current update; the current update's diagnostics are written into detector state for subsequent steps.
- Diffusion is applied after prediction/detector observation and before bgd_train_step. The diagnostic KL used for the next detector step is computed after the BGD update. For the proposal CUSUM path, the code separately records total prior-to-posterior KL and likelihood-only KL.
- The learner receives only the learner inputs and labels from the batch envelope. Environment truth is written to the evaluator-only trace after the learner update; the explicit oracle diffusion mode is separately labeled non-task-free.

Limits: this establishes ordering visible in source, not that every live worker used an identical loaded module or that a hidden-metadata poison test passed. Run manifests and summaries must attest the source fingerprint per completed attempt. This review is not a substitute for causal unit tests or runtime instrumentation.

### Label-access ordering caveat

Although the predictor's probability computation is independent of the current labels and happens before prequential scoring or training, train_run materializes envelope.learner.labels onto the device before calling posterior_predict. The source therefore enforces prediction-before-label-use and prediction-before-update, but it does not enforce a strict API boundary in which labels become accessible only after the prediction has been emitted. This is a protocol-interface caveat, not evidence that labels affect the prediction. A stronger task-free protocol audit should test or implement explicit delayed label release.


## Pinned upstream optimizer comparison

On 2026-11-24, a read-only server-side git ls-remote against https://github.com/igolan/bgd.git returned 275cab5dfd653d45863ba86fd547dec8d3e4f272 for both HEAD and refs/heads/master. This matches the hash pinned in upstream/bgd_original/UPSTREAM_PROVENANCE.md.

A source comparison of the vendored optimizer and NNTrainer found the same relevant BGD convention: PyTorch mean gradients are multiplied by batch size, gradients and gradient-times-epsilon are averaged across MC samples, the mean update uses -eta*sigma^2*E[g], and the original standard-deviation equation is applied before restoring weights to the posterior mean. The current DiagonalBGD uses an algebraically equivalent stable standard-deviation expression exp(-asinh(sigma*E[g*epsilon]/2)). No mismatch in these optimizer formulas or batch-gradient scaling was identified that explains the seed-9709 failure.

This is a narrow optimizer parity check against the vendored snapshot at the verified upstream commit. It does not establish complete end-to-end reproduction of the paper or verify all architectures, initializers, transforms, RNG behavior, or data schedules.


## Failed-run backend path

The seed-9709 failure manifest specifies backend=original. train_run therefore selects OriginalBGDAdapter, not the standalone DiagonalBGD class. The adapter delegates batch-gradient accumulation to the pinned upstream BGD optimizer, uses the same batch-size multiplier and MC accumulators, applies the original mean update, and uses the algebraically equivalent exp(-asinh(z)) stable scale update before restoring model weights to the mean. Thus the preceding optimizer formula comparison is applicable to this failed run through the adapter, but does not imply exact bitwise equality with the upstream float32 subtraction. The runtime source fingerprint and adapter code are preserved in the run manifest/summary; this static review does not replay the failing update.
