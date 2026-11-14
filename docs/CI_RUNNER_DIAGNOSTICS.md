# GitHub Actions execution visibility and local acceptance

## Observed CI state (2026-11-14)

The default GitHub Actions workflow is `.github/workflows/ci.yml`.
Multiple current `main` push runs have status `completed` with
conclusion `failure` only about **three seconds after run creation**.

For example, workflow run
`43600841868`, triggered on a November 14 commit, was created at
13:39:15Z and marked failed at 13:39:18Z. The connected Actions API
returned a single `tests` job with no available step records; an
attempt to fetch the redirected job log returned `BlobNotFound`.

**This does NOT establish that any Python test executed or failed.**
It also does not prove a specific root cause. Runner assignment,
workflow policy/permissions, repository Actions settings, GitHub
billing/usage restrictions, invalid runner initialization and Actions
storage availability are possible investigative areas, NOT verified
diagnoses.

Inspect the failed run in the actual GitHub Actions UI, including the
workflow-level error banner, runner queue status, repository Actions
settings and account usage/billing information. If GitHub has a
platform-side runner provisioning problem, modifying optimizer code
or endlessly rerunning the same workflow cannot fix it.

## CPU acceptance instructions on a complete checkout

```bash
python -m pip install -e ".[test,stats]"
python scripts/verify_upstream_integrity.py
python scripts/verify_foo_vb_integrity.py
python scripts/verify_vbs_integrity.py
python -m compileall -q src tests scripts
python -m pytest -q
```

Focused integrity/regression checks for the latest additions:

```bash
python -m pytest -q \
  tests/test_bgd_checkpoint_integrity.py \
  tests/test_bgd_sequential_parity.py \
  tests/test_dataset_preparation.py \
  tests/test_parallel_dispatch.py \
  tests/test_frozen_plan_immutability.py \
  tests/test_final_checkpoint_attestation.py \
  tests/test_exposure_accounting.py \
  tests/test_metric_integrity.py
```

CPU-only pinned-source numerical parity report:

```bash
python -m drift_aware_bgd audit-bgd-parity \
  --backbone toy --seed 43 --updates 8 --mc-samples 3 \
  --batch-size 7 --output results/parity/cpu_toy.json
```

To establish a meaningful acceptance result, save Python version,
package versions, exact Git HEAD, source fingerprint, complete test
exit codes/logs and all created reports. A passing short parity test
is not proof that the entire 181-step research roadmap or any
GPU/large-dataset experiments are complete.

No claim is made here that these tests passed in a full checkout; the
workflow diagnostic above is an access/observability limitation.
