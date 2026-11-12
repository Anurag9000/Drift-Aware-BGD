# Verification evidence: original-source BGD, 2026-11-11

## Exact original-source identity

- Authors' pinned original optimizer: `igolan/bgd` commit `275cab5dfd653d45863ba86fd547dec8d3e4f272`.
- Original `optimizers_lib/bgd_optimizer.py` Git blob SHA: `35c83810d6a29abd9cf987e387ead5920981ef98`.
- The complete vendored snapshot includes 23 non-metadata blobs with matching source Git IDs; four `.DS_Store` Finder metadata files are excluded.
- Original optimizer used for the isolated CPU numerical tests was checked to have precisely the same Git blob SHA before test execution.

## Actually executed local verification

- Execution context: standalone local reconstruction of the relevant source adapters, config, models and training-step helper, **not** a full clone of the GitHub research repository.
- CPU software: Python 3.13.5, PyTorch 2.10.0+cpu, pytest 9.0.2.
- Command: `PYTHONPATH=/mnt/data/bgd_validation/src python -m pytest -q /mnt/data/bgd_validation/tests`.
- Result: **12 passed in 2.01 seconds**.
- Scope: fixed-perturbation optimizer mean/STD parity across multiple steps/batch sizes, paired training-step parity, optimizer checkpoint/resume and selected diffusion/detector numerical tests.
- The local independently implemented optimizer and testing environment are reconstructed comparison components; their tests do not establish compatibility for the complete updated GitHub checkout.

## Explicitly not verified

- GitHub repository complete pytest and synthetic integration smoke suites.
- The newly added threshold fitter, variance-budget calibration and source-first shell pipeline on a fully checked-out repository.
- CUDA computation, real-MNIST execution, historical 2019 result reproduction, the planned 300-job study, and FOO-VB / irregular-shift baselines.
- Published scientific performance advantage, rate interaction or uncertainty-calibration improvements.

## CI status

- GitHub Actions latest source commit reported a failed `tests` job, but the available GitHub app response exposed no executed job steps or test logs. Failure cause is undetermined, **not** evidence of a passing or failing Python assertion.
- The repository's `scripts/run_source_first_pipeline.sh verify` is the acceptance gate to run on a real checkout. Do not advance to scientific reports until it executes successfully.

## Required next acceptance checks

1. Run all source-integrity tests and full pytest from the same source checkout.
2. Run synthetic integration and source-original versus independent BGD paired trajectories.
3. Run stationary calibrations on independent validation seeds and certify the frozen source fingerprint.
4. Run an original-source held-out pilot, diagnose posterior/detector traces stage by stage.
5. Run historical reference and only then scientific 41–45 multi-seed matrix when acceptance criteria pass.

## Additional code-only work after original optimizer CPU parity

The FOO-VB matrix numerical primitives, standalone optimizer, author-contraction parity tests, fixed-point residual tests and resume tests were added **after** the earlier 12/12 isolated BGD CPU pass. That earlier test pass gives no execution evidence about FOO-VB. The full GitHub repository's Actions runs continue to report failure without accessible executed steps/logs. Do not interpret these new test definitions as executed, nor treat preserved FOO-VB source as benchmark parity.

## Isolated CPU BGD retest and latest scientific checks

On 2026-11-11, reran `PYTHONPATH=src python -m pytest -q tests` within the pre-existing isolated `/mnt/data/bgd_validation` harness (partial reconstruction, not the full GitHub checkout). Result: 12 passed in 1.84s (torch 2.10.0+cpu, Python 3.13.5). This verifies only its original-BGD/core numerical tests. The new three-holdout CUSUM fitter, independent audit, occupancy criterion, three-seed Q-budget fitter and full GitHub checkout have not been executed in this environment. Recent GitHub Actions jobs have failed after about three seconds with no executed job steps or downloadable test logs; their failure cause is not established by test evidence.

## New unexecuted validation gates and resume checks (2026-11-12)

The active VG-BGD closed-loop stationary audit (seeds 9720/9721), reachable process-variance normalization, third frozen evidence SHA, six source/trace-integrity regression categories, and idempotent `ensure-run` command have been committed to GitHub main. The full checkout is unavailable in the container due to GitHub DNS restrictions; the GitHub Actions runner still reports failure with no executed job steps. Those tests are **defined, not executed**. None of these commits proves false-alarm control, model accuracy, a FOO-VB result, or a successful multi-seed research run.

## GitHub Actions runner limitation, latest observation

Run https://github.com/Anurag9000/Drift-Aware-BGD/actions/runs/43085459151 (commit c228318fd9ad0376f690123f040bf2f25ceee26e) completed as failure approximately three seconds after triggering. The GitHub jobs endpoint showed an empty steps array. Attempt to retrieve job 130748531580 logs returned an upstream 404 BlobNotFound. Therefore no Python traceback or actual test assertions are available. **Do not infer failed unit tests or successful regression execution from these statuses.** A full checkout on a functioning runner remains the acceptance requirement.

## Isolated immutable-artifact helper execution

On 2026-11-12, the current `frozen_artifacts.py` implementation was copied verbatim into a temporary isolated Python 3.13 environment and tested using pytest 9.0.2. Results before the atomic-publication extension: **5 passed in 0.06s** (creation, byte-identical reuse, mismatch rejection, opt-in enforcement and missing regenerated document), plus py_compile success. This does **not** represent a whole-checkout or GitHub CI pass. Additional atomic-initial-publication failure tests are now coded; a separate local rerun is required before claiming those tests passed.

## Isolated crash-safe evidence publication execution (2026-11-12)

After the atomic `os.link` publication improvement, the self-contained `frozen_artifacts.py` implementation was separately copied into the local Python 3.13 runtime and exercised using pytest 9.0.2. Results: **7 passed in 0.05 s**, with py_compile successful. The cases tested creation, byte-identical reuse, changed-provenance refusal, refusal without opt-in, missing temporary document, interrupted producer leaving NO partial permanent artifact, and missing initial candidate. This is isolated code-level evidence only; full GitHub checkout and all other experiment tests remain unexecuted here.

## Li et al. (2021) VBS original blob identity — Git tree verification

Selected VBS source archive: pinned `mandt-lab/variational-beam-search` main commit `e48456d852b51594a053ae5d7ed59684cb0f8eaf`. The 17 selected source files were copied into `upstream/vbs_original`. After committing, compared every resulting Git tree blob SHA with the corresponding original pinned upstream tree: **17/17 Git blob identities matched** (GitHub connector source inspection, not local pytest). Added the VBS integrity verifier to source-first preflight and GitHub CI. This does not imply any PyTorch VBS model runs or success of CI test steps.
