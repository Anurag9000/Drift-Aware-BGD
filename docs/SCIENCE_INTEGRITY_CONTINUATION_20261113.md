# Scientific-integrity continuation — 2026-11-13

This ledger records source-level changes made directly to `main` during the latest continuation. It is intentionally separate from the broader `COMPLETION_LEDGER.md`.

## Implemented (source present; integrated GitHub pytest not yet verified)

1. **Frozen adaptation target reuse guard**: `run-plan` and `ensure-run` compare requested adaptation-reference values and SHA-256 against the existing manifest *before* reusing a completed run. A different target is a different reported adaptation experiment, even when model weights are unchanged.
2. **Paired-analysis target identity**: aggregation retains the frozen adaptation target hash; the analysis design keeps incompatible target definitions separate.
3. **Normalized comparison protocol**: paired method comparisons may differ intentionally in method, random seed and transition duration, but not silently in other optimizer or detector hyperparameters. The corresponding normalized protocol hash is recorded.
4. **Matched-seed Pareto frontiers**: objective means are computed over the intersection of complete seeds for all compared methods. Report common seed counts; reject duplicate method/seed results and omit frontiers with no common seeds.
5. **Multiclass Brier**: periodic per-domain Brier scores (sum of per-class squared errors, range [0,2]) and prequential Brier are logged. Final seen-domain Brier/ECE, summary consistency, aggregate CSV, statistical analysis and plots now use these metrics.
6. **Exact dataset content identity**: the already-present `data_integrity.py` hashes prepared train/validation/test tensors. Aggregation now retains a combined digest. `analysis.py` checks that methods paired on a *given seed* used identical dataset content. Distinct independent seeds are intentionally allowed to have distinct data hashes; putting a dataset hash in the across-seed design key would make a multi-seed study impossible.

## Verified isolated execution (not full checkout)

On a local Python 3.13 / pytest 9 / PyTorch 2.10 CPU harness:

- Frozen-artifact/target modules: 19 isolated cases passed.
- Evaluator scheduling: 4 isolated cases passed.
- Manually transcribed seed-matched Pareto function: 4 isolated cases passed.
- Combined locally rerun harness: **27 tests passed**.

The Pareto checks validate a manual source transcription, **not an exact GitHub analysis module checkout**. The whole repository, integration tests, real MNIST studies, CUDA calculations and research performance claims are **NOT verified by those tests**.

## Current execution barrier

The container cannot resolve github.com for a full `git clone`. GitHub Actions continues to fail within seconds, without accessible executed-step logs. The cause is not established; a failed workflow without logs is not evidence of a particular Python test failure.

On a capable checkout, the mandatory gate is:

```bash
git pull --ff-only origin main
python -m pip install -e ".[test,stats,plot]"
bash scripts/run_source_first_pipeline.sh verify
```

Next gates are a truly passing whole-checkout test run; synthetic end-to-end, source-original BGD parity; calibration and closed-loop stationary audits; the matched GPU pilot; multi-seed scientific experiments; and confirmatory held-out analyses.

**Do not treat code committed or tests authored as experimental results.**
