# Track B — execution handoff

**Scope:** original BGD research and mechanisms/diagnostics, with **no VG-BGD or process-noise treatment**. VBS and matrix FOO-VB are separately identified external comparators. Existing results are preserved; do not declare the historical B128 gate passed.

## Frozen campaign

The immutable JSONL roster is `configs/track_b/jobs.jsonl`, with the count manifest and auxiliary roster beside it. It contains 309 logical entries, including 12 historical-success candidates and one recorded historical scientific failure; 296 provisionally outstanding training configurations remain. Twelve historical successes must be audited on the actual hosts, not blindly accepted. Unverified historical results are blocked, not silently rerun. The 300 cap applies to planned new scientific training configurations, not smoke tests, partial memory profiles or infrastructure retries.

| Block | Logical | Provisionally outstanding | Purpose |
|---|---:|---:|---|
| B01 | 88 | 75 | Selective continuation of 64 distinct archived conditions, paired primary seeds, strong-drift priorities |
| B02 | 20 | 20 | Gaussian R3200 completion |
| B03 | 3 | 3 | Source-original modern paper-protocol emulation |
| B04 | 40 | 40 | Rotation endpoints 15/30/60/90 degrees and mixture/continuous contrasts |
| B05 | 20 | 20 | Stationary CIFAR competence then mild/strong, abrupt/gradual |
| B06 | 10 | 10 | Localized label corruption, matched clean controls |
| B07 | 20 | 20 | B16/B32 sensitivity with B128 references |
| B08 | 10 | 10 | Matrix FOO-VB |
| B09 | 10 | 10 | Neural VBS adaptation, not author reproduction |
| B10 | 37 | 37 | Numerical diagnostics and disjoint passive-detector cohorts |
| B11 | 20 | 20 | Frozen std, uniform mean scaling, mean-only and update-magnitude SGD |
| B12 | 10 | 10 | Nuisance covariate vs conditional-label drift |
| B13 | 5 | 5 | Clean stationary controls |
| B14 | 10 | 10 | Shared smaller-network BGD references for external comparisons |
| B15 | 1 | 1 | Independent training-only SGD step-magnitude calibration |
| B16 | 5 | 5 | Scoped independent-init stationary adaptation targets |

B01 is a prospective reduced replacement for the 335-row supplemental plan, not an assertion that the original campaign was completed. Selection uses configuration/seed only. Deferred historical indices are explicitly recorded. B05 thresholds (mean >= .50, every seed >= .40) and calibrated .015/.1 BGD are scoped prospective choices. B14 uses a 32-wide modern MLP, 4000 updates, B32 for a genuinely shared input stream; equal updates are not equal computation. B16 uses the seed-9711 stream only. B12 scenarios do not match TV magnitude. The original unstable configuration stays unchanged where used.

## Prepare safely (on the authorized coordinator and execution hosts)

1. Verify live source/results/attempts and discover actual project, data and environment paths. Preserve uncommitted work. Use the same reviewed `main` commit on all four execution hosts; fast-forward only, do not reset existing research or delete outputs. Do not copy machine credentials into the repository.
2. Install the project dependencies in existing approved isolated environments (see project pyproject), including test/statistics requirements. Confirm the authorized dataset locations; do not silently change splits. Verify SSH aliases and known host keys, and use the existing B550 jump route. Configure a private local H100 SSH alias for the authorized account and both H100 devices. The laptop GPU is not in this five-device production fleet.
3. Copy `configs/track_b/fleet.example.json` to a private file outside the repository. Replace all placeholder paths with verified absolute paths; keep only the authorized four hosts and five devices. Use existing SSH keys/agent or approved secure authentication. Never add passwords or disable host-key checks.
4. Run the following from the reviewed checkout, using its environment:

```bash
python -m drift_aware_bgd.track_b_plan
python scripts/track_b_fleet.py audit --fleet /absolute/private/fleet.json
```

The runtime gates are mandatory: each host must pass the pinned upstream BGD/FOO/VBS integrity checks, compileall, full pytest (including new CPU integration tests), dataset availability and GPU arithmetic smoke checks. Per-family GPU partial training profiles measure real process memory before admission. A stale preparation receipt or source/ledger mismatch blocks launch. **An archived green test receipt is not proof that this new implementation passes.**

## Launch

Only after verifying the earlier stop request has been lifted and no conflicting production attempts exist, start a durable local tmux session with:

```bash
bash scripts/run_track_b_fleet.sh /absolute/private/fleet.json
```

The wrapper audits, prepares, profiles, launches, and runs the auxiliary evidence stage. Alternatively run `prepare`, `profile`, and `run` as separate actions of `scripts/track_b_fleet.py --fleet ...` (action first). The default is no downloads. Explicit `prepare --download` is available only with authorized dataset acquisition.

The fleet controller maintains a durable local state JSON and append-only event log; detached remote supervisors own their attempts and survive SSH/controller loss. The lock prevents duplicate local coordinators. It reconciles all four hosts before launching, refuses unknown same-checkout legacy training, and uses immutable config/commit/ledger identity and attempt directories. Do not run another independent scheduler against these jobs. Existing interrupted attempts are preserved; a changed package fingerprint prohibits direct resume. Fresh attempts are explicitly distinct; exact old-source resume is a separate operator action after verifying checkpoint identity, not automatic.

Admission uses measured process VRAM, pending growth reservations, minimum free RAM/disk and a safety margin, never GPU utilization. It keeps admitting fitting jobs across the five GPUs without a fixed concurrency cap; terminal events trigger immediate refill. When only polling, one consolidated poll is allowed per 600 seconds. No unrelated process is terminated. Shared workloads may make literal full VRAM occupancy unsafe or impossible.

## Recovery and evidence

```bash
python scripts/track_b_fleet.py status --fleet /absolute/private/fleet.json
python scripts/track_b_fleet.py retry --fleet /absolute/private/fleet.json --job-id JOB_ID --reason "Exact verified infrastructure correction"
python scripts/run_track_b_auxiliary.py --fleet /absolute/private/fleet.json --state results/track_b_controller/state.json
```

Retry is only for verified infrastructure/invalid-result corrections, not scientific numerical failures. OOM retries increase the memory reservation while preserving the scientific configuration. Diagnose other defects from trace/log/checkpoint receipts, test and commit corrections on main, synchronize hosts and reprepare before retry. Uncertain launches require audit; never reassign a potentially live attempt. Do not clear the ledger to force success. The completion result is nonzero for any unresolved training or auxiliary result.

The auxiliary runner verifies summary hashes against controller receipts, collects compact evidence without moving checkpoints, writes seed-level and per-condition descriptive statistics (source fingerprints are not pooled), runs analytic CPU Bayesian references, disjoint passive-detector replays, checkpoint parameter-importance/gradient/inference probes, corruption/return analyses, scoped adaptation targets and historical inference. Missing or failed evidence remains explicit. VBS held-out scores and BGD retention are distinct; no fabricated retention score. A10 is an analytical offline reference, not a trained neural joint oracle. Any such additional neural control needs an explicit new roster entry and budget.

All results are generated on the execution hosts and local authorized result storage; do not commit large raw artifacts or credentials. Do not claim hypothesis success from the existence of code, job rows, or partial probes. The research paper must distinguish descriptive coverage, scientific failure, and statistically supported comparisons.
