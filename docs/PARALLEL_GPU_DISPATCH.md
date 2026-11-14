# Bounded multi-GPU execution of frozen experiment plans

The dispatcher uses the existing validated `run-plan` command with an exact
zero-based `--job-index`. Each worker is a fresh Python process; no
alternative optimizer or training loop is introduced.

## Prepare the source, data and immutable plan first

```bash
python -m compileall -q src tests scripts
python -m pytest -q
python -m drift_aware_bgd preflight-plan \
  --plan-path results/plans/proposal.jsonl --expected-jobs 300

# Stage the required datasets before dispatching workers.
# The parallel dispatcher passes --no-download to each job, avoiding
# simultaneous writes into torchvision download/cache directories.
```

A hardware-free assignment preview:

```bash
python -m drift_aware_bgd dispatch-parallel \
 --plan-path results/plans/proposal.jsonl \
 --output results/dispatch_preview \
 --device cuda --gpu-ids 0,1,2,3 \
 --max-jobs-per-device 1 --expected-jobs 300 \
 --eval-split test --dry-run
```

Actual execution on a four-GPU machine:

```bash
python -m drift_aware_bgd dispatch-parallel \
 --plan-path results/plans/proposal.jsonl \
 --output results/dispatch_20261114_gpu4 \
 --device cuda --gpu-ids 0,1,2,3 \
 --max-jobs-per-device 1 --expected-jobs 300 \
 --data-root data --eval-split test
```

For CPU debugging use `--device cpu` without `--gpu-ids`, and
`--max-jobs-per-device 1` initially.

### Scheduling, failure handling and reproducibility

- All jobs are indexed against the exact SHA256-pinned plan.
- Each job's model, data and transformation seeds remain unchanged.
- Each GPU gets a deterministic round-robin subset; scheduling never
  changes experiment design or drops the last jobs.
- A worker receives only its assigned CUDA device through
  `CUDA_VISIBLE_DEVICES`, or has GPUs hidden for CPU work.
- Every worker invokes `run-plan --job-index N --no-download`, which
  reuses the existing checkpoint-resume, completed-result validation,
  source fingerprint and target-identity checks.
- The default is **one active job per GPU**. Larger concurrent counts
  can exhaust memory even when the static parameter-state lower bound
  looks small; activations, posterior Monte Carlo samples, optimizers,
  CUDA context and external GPU users require measured headroom.
- A nonzero worker return code stops submission of subsequent jobs.
  Already executing workers finish. The result manifest explicitly
  identifies passed, failed and not-started jobs.
- The launcher uses a nonblocking lock on the plan to reject another
  simultaneous dispatcher for that exact plan.
- A dispatch output folder is create-only. To retry a failed session,
  use a NEW dispatch output folder with the SAME frozen plan. Successful
  completed result directories are independently revalidated and reused;
  interrupted runs with checkpoints may resume.

After the dispatcher returns successfully, independently check the
complete paired study:

```bash
python -m drift_aware_bgd audit-plan \
 --plan-path results/plans/proposal.jsonl \
 --required-methods none,proposal_constant,proposal_global,proposal_selective \
 --expected-jobs 300 --expected-strata 75
```

**Scope:** job placement is bounded, not a measured memory-pressure
optimizer. It does not dynamically move running models between CPU/GPU
or split one model across accelerators. No actual GPU run is represented
by writing this implementation.
