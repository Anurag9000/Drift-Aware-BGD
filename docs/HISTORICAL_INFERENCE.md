# Original 2019 BGD: five historical inference rules

The pinned `upstream/bgd_original/nn_utils/NNTrainer.py` implements
five materially different evaluation methods. A source-compatible
experiment must distinguish them. The modern repository's standard
posterior predictive evaluator uses averaged probabilities and is
**not** identical to the author's `test_mc` metric.

| Original author mode | Weight sampling | Accuracy decision |
|---|---|---|
| `map` | Deterministic posterior mean, 1 forward | Mean-weight prediction |
| `test_mc` | Current posterior sigma, K forwards | **Average of K individual accuracies** |
| `committee` | Current posterior sigma, committee K forwards | Majority vote of K argmax classes |
| `agg_softmax` | Current posterior sigma, K forwards | Argmax of average K softmax vectors |
| `init_std` | Fixed initial `std_init`, K forwards | Average of K individual accuracies |

The source uses smallest-class-index `argmax` tie resolution in
committee votes. For every mode, the source's loss is the average
per-draw cross-entropy. The audit reports loss under this exact
definition; it deliberately does not call the ensemble predictive
NLL the historical mean-draw loss.

## Read-only evaluation

First reproduce an independently validated, completed original
paper-profile BGD run using
`scripts/run_original_paper_reference.sh` on suitable hardware.
Then execute:

```bash
python -m drift_aware_bgd audit-historical-inference \
  --run-dir results/your_original_paper_run \
  --data-root data \
  --device cuda \
  --modes map,test_mc,committee,agg_softmax,init_std \
  --mc-samples 10 --committee-size 10 --batch-size 256 \
  --output results/historical_inference/five_modes.json
```

The audit requires an independently valid completed source-original
diagonal BGD checkpoint, the historical Permuted-MNIST
`paper_profile` scenario, the official test split, and the pinned
200-200 MLP. It never downloads data or performs optimizer updates.

The checkpoint is loaded into a separate model. The five modes are
evaluated using reproducible, privately seeded random generators
independent of the saved training/prediction/evaluation RNG. The
current posterior mean is restored after every batch; `init_std`
does not overwrite stored uncertainty. Modes using the same posterior
sigma start from the same random sampling seed, making
`test_mc`/committee/aggregated-softmax comparisons interpretable.

The output is create-only and includes run/source/checkpoint SHA256,
per-domain and example-weighted accuracy, original average-draw loss,
mode-specific model-forward count, and unambiguous `0..1` accuracy
units (rather than the original trainer's displayed 0–100 percentages).

## Fidelity boundaries

This reproduces the author's **inference-rule definitions**, not the
2019 Tensor/PyTorch RNG streams, original evaluation iteration order,
original hardware behavior or final reported benchmark numbers.

The author source itself performs repeated model randomization using
legacy implementation details. Any claim of bitwise historical
reproduction requires separate sample-level legacy RNG replay and
original model/sampler/emulation parity.

Do not use a favorable historical test mode to select new
hyperparameters on confirmatory test data. This is a post-training,
report-all-modes reference audit.

The module and focused tests have been committed but not observed
passing in the full repository checkout in this chat.
