# Prepare and fingerprint datasets before parallel CPU/GPU execution

The frozen research plan now supports a single-process, source-bound
dataset-preparation phase. Each unique raw train/validation/test split
is prepared once, before the GPU launcher spawns any workers. This
eliminates concurrent torchvision download/cache writes and documents
exact source data provenance.

The raw dataset preparation key includes only fields that genuinely
affect the base training pool or stratified train/validation split:

- Synthetic and synthetic_rotation: fixed seeded 10-class prototype pools.
- Gaussian: training RNG seed, dimensions, class separation, Gaussian
  standard deviation, and train/validation/test sample counts.
- Permuted, rotated and continuous_rotation MNIST: common MNIST source
  family, training seed and validation split size.
- CIFAR-10: source family, training seed and validation split size.

Drift rate, severity, transformation seed, diffusion mode and detector
settings never change the untransformed dataset split; they belong to
the online experiment plan, not dataset download/materialization.
Different training seeds generate different real-dataset split keys
where applicable.

## Source-first preparation

```bash
# Make the full predeclared plan first.
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/proposal.jsonl --expected-jobs 300

# Download real public datasets once, materialize source train/val/test
# splits and record their ordered tensor byte hashes.
python -m drift_aware_bgd prepare-plan-data \
  --plan-path results/plans/proposal.jsonl \
  --data-root data \
  --output results/provenance/datasets_proposal.json

# Verify every planned job is covered by a valid source/data receipt.
python -m drift_aware_bgd verify-plan-data \
  --plan-path results/plans/proposal.jsonl \
  --data-root data \
  --receipt results/provenance/datasets_proposal.json

# For offline existing datasets, add --no-download to prepare-plan-data.
# Synthetic/Gaussian datasets never require network download.
```

The preparation receipt is create-only. It records the full frozen
plan SHA256, repository source fingerprint, resolved data directory,
dataset family and split settings, train/validation/test ordered
tensor-content SHA256 values, pool cardinality and every planned job
index grouped by raw dataset identity. Real MNIST and CIFAR-10 splits
are stratified and independently seeded according to the existing
source loaders.

The receipt check rejects a changed code revision, plan, data-root
path, missing/repeated job coverage, wrong source cardinality and
malformed split hashes.

## Parallel execution using the receipt

```bash
python -m drift_aware_bgd dispatch-parallel \
  --plan-path results/plans/proposal.jsonl \
  --dataset-receipt results/provenance/datasets_proposal.json \
  --data-root data --device cuda --gpu-ids 0,1 \
  --max-jobs-per-device 1 --expected-jobs 300 \
  --eval-split test \
  --output results/dispatch/primary_two_gpus
```

Each worker inherits `run-plan --job-index ... --no-download`.
It reopens the prepared source dataset and independently recomputes
dataset fingerprints as part of normal training. A preparation
receipt alone does NOT prove the underlying files remained unchanged
after staging; scientific result validation requires the worker's own
dataset hash/provenance.

The source-first shell script also supports the complete GPU mode:

```bash
DEVICE=cuda LIMIT=0 PARALLEL_GPU_IDS=0,1 \
  PARALLEL_JOBS_PER_GPU=1 \
  bash scripts/run_source_first_pipeline.sh primary
```

This runs source verification and the existing frozen calibration
preflights, creates the complete primary plan, prepares/reuses the
source-and-plan-specific data receipt, verifies it, and dispatches the
complete plan through bounded separate GPU workers. It does NOT start
background jobs after the shell process exits. When retrying a failed
dispatch, use a new `PARALLEL_DISPATCH_OUTPUT` directory with the
same plan and pinned source. Do not silently select successful jobs
or switch evaluation splits between attempts.

**Status:** This code and its tests have been committed. The full
checkout tests and hardware training have not been observed passing in
this conversation. Network access, data size, disk budget and
train/test reuse must be validated on the execution machine.
