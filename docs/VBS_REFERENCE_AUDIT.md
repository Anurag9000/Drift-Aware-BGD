# Li et al. 2021 Variational Beam Search — Implementation boundaries

Original authors' repository: https://github.com/mandt-lab/variational-beam-search, pinned to `e48456d852b51594a053ae5d7ed59684cb0f8eaf`.

## Algorithm fidelity requirements

VBS maintains a beam of multiple alternative Bayesian hypotheses about change/no-change. Each candidate has its own variational posterior, evidence/ELBO contribution, change history and posterior hypothesis probability. The algorithm proposes two children per beam member, updates and scores them, prunes candidates and combines retained predictions by hypothesis weights. The original toy implementation has tractable Gaussian operations. The neural implementation uses TensorFlow 1.x and a multiple-GPU hypothesis protocol. Its update cannot be replaced by a single CUSUM-gated BGD variance inflation while still being called VBS.

## Completed

The untouched MIT-licensed original source snapshot is preserved under `upstream/vbs_original`: 17 selected toy, real-data, neural-learning and supporting text/code files. The integrity verifier checks their original Git blob IDs. The common code fingerprint now includes the vendored VBS Python files so changes invalidate prior run provenance.

## Not yet implemented at the time of the source snapshot

Superseded in part: the sections below describe the PyTorch adaptation added afterwards. Published-experiment reproduction and compute matching remain open.

- A source-equivalent PyTorch neural variational-hypothesis posterior/updater.
- Source-equivalent log evidence/ELBO scores, change prior/broadening, hypothesis branching, beam pruning and predictive mixture.
- Per-hypothesis optimizer/RNG/stream state and deterministic checkpoint recovery.
- Original toy and published neural experiment reproduction on modern hardware.
- A validated bridge to the task-free controlled streams; hyperparameter and compute matching.

Therefore **VBS is NOT part of the scientific comparison matrix**, and merely importing source files is not treated as algorithm implementation.

## Independently ported conjugate-Gaussian toy VBS (new)

Added `src/drift_aware_bgd/vbs_gaussian.py`: sequential change/no-change Gaussian conjugate update, original two-branch ELBO comparison, stable logistic hypothesis scores, top-B pruning, per-hypothesis decision history, predictive Gaussian mixture and exact checkpoint/resume. The source deliberately represents only valid hypotheses, instead of retaining the original toy's artificial high-score/dummy unused slots. `tests/test_vbs_gaussian.py` invokes the pinned original authors' `variational_beam_search` source for deterministic beam sizes 1–4 and compares posterior mean, variance, accumulated log score and full decision history. Source imports restore their NumPy global RNG state. This parity relates to the tractable toy, **not** a neural VBS algorithm or direct evidence of performance on real image streams.

## Experimental PyTorch online neural beam (source-aligned hypothesis mechanics)

Implemented `vbs_neural.NeuralVBS` for an **explicitly new, task-free per-minibatch setting**. It maintains independent factorized Gaussian parameter posteriors per beam hypothesis; each parent proposes stay (unchanged prior standard deviations) and jump (source-style multiplicative standard-deviation broadening). Each child performs independent Monte Carlo variational optimization against its corresponding prior, is scored with a post-training ELBO estimate, and is ranked by the authors' conditional Bernoulli ELBO-difference score and original parent-diversified beam selection. Predictions form a normalized weighted mixture of retained posteriors. The code uses independent stochastic generators for training and prediction, counts both training and evidence MC forwards, forbids hidden task/domain signals, and saves entire posterior, hypothesis and RNG state for restart.

**Scientific distinction:** The original neural VBS processes externally chunked tasks and trains candidates for epochs with an independent TF1 convolutional Bayesian net. This Python 2.x/TF1-era experiment is not directly replayed here. A per-minibatch mean-field PyTorch MLP is a transparent *adaptation*, not an author-faithful published CIFAR/SVHN reproduction. Hyperparameters, KL/batch normalization and evidence budgets need independent evaluation. The core is CODED but whole-repository execution is pending. It is intentionally NOT registered as BGD's `optimizer` and does not enter the 300-job VG-BGD matrix.

## Source-consistent no-jump VCL control

In the original neural VBS helper, `diffusion == 1.0` generates only the `s_t=0` (stay) candidate. The PyTorch online adaptation now follows that rule: `broaden_factor=1.0` disables change branching and retains one continually updated posterior (VCL-style control). This avoids treating identical prior distributions as distinct change hypotheses. This is a mechanistic control, **not yet paper-faithful VCL benchmark reproduction**.

## Bounded VBS change-history state

The authors' neural helper truncates old change-point decisions after a configured `max_decision_length` (default 2000). The online PyTorch adaptation now likewise keeps a bounded suffix of the last `decision_history_limit=2000` decisions per hypothesis, without dropping the underlying posterior or accumulated evidence score. Prequential logs and resume-checkpoint validation enforce the suffix length `min(completed_steps, limit)`. This limits historical path storage independent of stream length; per-step trace size remains O(limit), so extremely long streams may additionally require periodic/sampled diagnostics.

## Known limitation: the jump hypothesis is never selected in the recorded runs

In all ten recorded neural VBS runs (Track B block B09) `change_probability` is 0.0 at every step. The stay and jump children both start at the parent posterior, and the jump child's broadened prior gives it a KL penalty at initialisation (about 0.128 nats per parameter for a broadening factor of 1.5, times beta, divided by the batch size) that two Adam steps cannot remove. The ELBO gap therefore reflects the initialisation and not the data. These runs behave as a single continually updated posterior and must not be reported as a VBS baseline. A usable adaptation needs a different jump initialisation or a much larger inner-step budget, validated on development seeds.
