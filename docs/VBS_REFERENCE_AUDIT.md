# Li et al. 2021 Variational Beam Search — Implementation boundaries

Original authors' repository: https://github.com/mandt-lab/variational-beam-search, pinned to `e48456d852b51594a053ae5d7ed59684cb0f8eaf`.

## Algorithm fidelity requirements

VBS maintains a beam of multiple alternative Bayesian hypotheses about change/no-change. Each candidate has its own variational posterior, evidence/ELBO contribution, change history and posterior hypothesis probability. The algorithm proposes two children per beam member, updates and scores them, prunes candidates and combines retained predictions by hypothesis weights. The original toy implementation has tractable Gaussian operations. The neural implementation uses TensorFlow 1.x and a multiple-GPU hypothesis protocol. Its update cannot be replaced by a single CUSUM-gated BGD variance inflation while still being called VBS.

## Completed

The untouched MIT-licensed original source snapshot is preserved under `upstream/vbs_original`: 17 selected toy, real-data, neural-learning and supporting text/code files. The integrity verifier checks their original Git blob IDs. The common code fingerprint now includes the vendored VBS Python files so changes invalidate prior run provenance.

## Not yet implemented

- A source-equivalent PyTorch neural variational-hypothesis posterior/updater.
- Source-equivalent log evidence/ELBO scores, change prior/broadening, hypothesis branching, beam pruning and predictive mixture.
- Per-hypothesis optimizer/RNG/stream state and deterministic checkpoint recovery.
- Original toy and published neural experiment reproduction on modern hardware.
- A validated bridge to the task-free controlled streams; hyperparameter and compute matching.

Therefore **VBS is NOT part of the scientific comparison matrix**, and merely importing source files is not treated as algorithm implementation.

## Independently ported conjugate-Gaussian toy VBS (new)

Added `src/drift_aware_bgd/vbs_gaussian.py`: sequential change/no-change Gaussian conjugate update, original two-branch ELBO comparison, stable logistic hypothesis scores, top-B pruning, per-hypothesis decision history, predictive Gaussian mixture and exact checkpoint/resume. The source deliberately represents only valid hypotheses, instead of retaining the original toy's artificial high-score/dummy unused slots. `tests/test_vbs_gaussian.py` invokes the pinned original authors' `variational_beam_search` source for deterministic beam sizes 1–4 and compares posterior mean, variance, accumulated log score and full decision history. Source imports restore their NumPy global RNG state. This parity relates to the tractable toy, **not** a neural VBS algorithm or direct evidence of performance on real image streams.
