# Independent final held-out replay for BGD, VG-BGD, FOO-VB and point estimators

Completed checkpoints now retain `final_eval_rng_start`, the independent
generator state immediately **before** the final stochastic posterior
prediction. This is different from the normal saved `rng_eval` state, which
is after the evaluator has already consumed prediction samples.

```bash
python -m drift_aware_bgd validate results/some_run --replay-heldout
```

The audit reloads the original train/validation/test dataset, recomputes
their content fingerprints, reconstructs the recorded model/optimizer,
restores the final checkpoint and final evaluator RNG, and recomputes
per-domain accuracy/NLL/ECE/Brier on the originally chosen held-out split.

Run on the same resolved numerical device as the original when strict
tolerance is desired. A missing CUDA device refuses replay instead of
silently falling back to CPU, which might produce different floating point
results. Runtime dataset downloads are disabled by default.

This is a code-level capability. Large real-dataset/GPU replay has NOT
been verified in this session. Replay does not prove that an adversary
cannot rewrite checkpoint bytes, source manifests and summaries together;
source provenance and independent publication attestation remain separate.
