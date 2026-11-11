"""Independent, no-retuning CUSUM stationary false-alarm audit.

Selection uses the frozen 9701 / 9703-9705 reference; this pass checks
separately seeded 9706+ stationary traces. No adaptation/test outcomes or
environmental task labels are read. A failure writes an immutable diagnostic
and makes the CLI exit nonzero: it never changes thresholds automatically.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import math

from .config import DetectorConfig, RunConfig
from .proposal_thresholds import replay_stationary_alarm_rate, _uncertainty_label
from .provenance import source_fingerprint
from .proposal_calibration import stationary_reference_protocol
from .seed_splits import assert_reserved_seed_separation


def audit_frozen_cusum(calibration_path: str, run_dirs: list[str], output: str,
                       *, min_runs: int = 2, min_steps: int = 2000) -> dict:
    if not run_dirs or min_runs < 1 or min_steps < 1:
        raise ValueError("Invalid independent CUSUM audit requirements")
    frozen_bytes = Path(calibration_path).read_bytes()
    frozen = json.loads(frozen_bytes)
    fingerprint = source_fingerprint()
    if frozen.get("method") != "proposal_cusum":
        raise ValueError("Wrong CUSUM method in frozen calibration")
    if frozen.get("code_fingerprint") != fingerprint:
        raise ValueError("CUSUM calibration source revision mismatch")
    thresh = frozen.get("threshold_calibration") or {}
    if not thresh.get("calibrated", False):
        raise ValueError("Cannot audit uncalibrated CUSUM thresholds")
    if (thresh.get("stationary_holdout_run_count", 0) < 3 or
            thresh.get("stationary_holdout_total_steps", 0) < 3000):
        raise ValueError("Original CUSUM selection lacks sufficient independent holdouts")
    normalizers = frozen.get("calibration")
    if not isinstance(normalizers, dict):
        raise ValueError("Missing frozen CUSUM normalizers")
    selected = thresh.get("selected") or {}
    rate_limit = float(thresh.get("target_false_alarms_per_1000", -1))
    if not math.isfinite(rate_limit) or not 0 <= rate_limit <= 1000:
        raise ValueError("Invalid frozen stationary false-alarm budget")
    occupancy_limit = float(thresh.get("max_stationary_active_fraction", -1))
    if not math.isfinite(occupancy_limit) or not 0 <= occupancy_limit <= 1:
        raise ValueError("Missing or invalid frozen detector occupancy budget")
    policy = frozen.get("signal_policy") or {}
    source_protocol = frozen.get("stationary_reference_protocol")
    if not isinstance(source_protocol, dict):
        raise ValueError("Frozen CUSUM missing matching stationary protocol")
    base = DetectorConfig(**{k:v for k,v in policy.items() if v is not None})
    detector_cfg = replace(
        base, enabled=True, mode="proposal_cusum", calibration=normalizers,
        cusum_kappa=selected["cusum_kappa"],
        cusum_low=selected["cusum_low"], cusum_high=selected["cusum_high"])
    detector_cfg.validate()
    used_seeds = {41, 42, 43, 44, 45, 901, 9702}
    for record in frozen.get("sources", []) + thresh.get("sources", []):
        if "seed" not in record or "training_seed" not in record:
            raise ValueError("Frozen detector sources need explicit RNG seed provenance")
        used_seeds.update((int(record["seed"]), int(record["training_seed"])))
    seen_paths = set()
    sources = []
    alarm_count, exposure, eligible_exposure, active_count = 0, 0, 0, 0
    for name in run_dirs:
        root = Path(name)
        location = str(root.resolve())
        if location in seen_paths:
            raise ValueError("Repeated audit trace")
        seen_paths.add(location)
        manifest = json.loads((root/"manifest.json").read_text())
        summary = json.loads((root/"summary.json").read_text())
        cfg = RunConfig.from_dict(manifest["config"])
        if manifest.get("config_digest") != cfg.digest():
            raise ValueError("Audit source configuration digest mismatch")
        if (manifest.get("status") != "completed" or
                summary.get("status") != "completed" or
                summary.get("completed_steps") != cfg.stream.total_steps or
                manifest.get("evaluation_split") != "validation" or
                manifest.get("code_fingerprint") != fingerprint or
                summary.get("code_fingerprint") != fingerprint):
            raise ValueError("Audit must use completed, source-matched validation traces")
        if (cfg.stream.scenario != "stationary" or
                cfg.diffusion.mode != "none" or
                cfg.bgd.backend != "original" or cfg.bgd.optimizer != "bgd" or
                cfg.detector.mode != "proposal_cusum" or cfg.detector.enabled):
            raise ValueError("Audit reference must be stationary, disabled original BGD")
        if stationary_reference_protocol(cfg) != source_protocol:
            raise ValueError("Independent CUSUM audit changed frozen stationary source protocol")
        for key in policy:
            actual = getattr(cfg.detector, key)
            wanted = policy[key]
            if wanted is not None and (
                list(actual) if isinstance(actual, tuple) else actual
            ) != wanted:
                raise ValueError("Audit reference changed frozen signal policy")
        assert_reserved_seed_separation(
            cfg.seed, cfg.stream.training_seed, role="passive_audit")
        if (cfg.seed in used_seeds or cfg.stream.training_seed in used_seeds):
            raise ValueError("Audit source shares frozen/previous experiment RNG seeds")
        used_seeds.update((cfg.seed, cfg.stream.training_seed))
        raw=(root/"prequential.jsonl").read_bytes()
        rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != cfg.stream.total_steps:
            raise ValueError("Incomplete CUSUM audit trace")
        measured = replay_stationary_alarm_rate(rows, detector_cfg)
        alarm_count += measured["alarms"]
        exposure += measured["steps"]
        eligible_exposure += measured["eligible_steps"]
        active_count += measured["active_steps"]
        sources.append({
            "run_dir": location,
            "seed": cfg.seed,
            "training_seed": cfg.stream.training_seed,
            "config_digest": cfg.digest(),
            "trace_sha256": hashlib.sha256(raw).hexdigest(),
            "measured": measured,
        })
    if len(sources) < min_runs or exposure < min_steps:
        raise ValueError("Independent CUSUM audit needs more full stationary runs")
    empirical = 1000*alarm_count/eligible_exposure
    active_fraction = active_count/eligible_exposure
    passed = (empirical <= rate_limit and active_fraction <= occupancy_limit)
    result={
        "method": "independent_cusum_stationary_audit",
        "passed": bool(passed),
        "claim_scope": "Independently seeded stationary empirical audit only; not population FPR guarantee",
        "frozen_calibration_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "code_fingerprint": fingerprint,
        "frozen_target_false_alarms_per_1000": rate_limit,
        "alarms": alarm_count,
        "steps": exposure,
        "eligible_steps": eligible_exposure,
        "audited_run_count": len(sources),
        "empirical_false_alarms_per_1000": empirical,
        "active_steps": active_count,
        "stationary_active_fraction": active_fraction,
        "frozen_max_stationary_active_fraction": occupancy_limit,
        **_uncertainty_label(alarm_count, eligible_exposure),
        "sources": sources,
    }
    destination=Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n")
    return result
