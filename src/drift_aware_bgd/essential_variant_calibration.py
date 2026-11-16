"""Passive-only calibration of five CUSUM signal/persistence variants.

The original stationary traces were generated with the detector disabled and
Q=0, so detector weights do not change learner or environment behavior.
Threshold selection and false-alarm audits use disjoint stationary partitions.
The resulting artifacts do NOT certify active feedback safety.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import hashlib
import json
from .config import DetectorConfig, RunConfig
from .proposal_thresholds import fit_disjoint_cusum_thresholds, replay_stationary_alarm_rate
from .provenance import source_fingerprint

POLICIES = {
    "surprise_immediate": ((1., 0., 0.), True),
    "surprise_persistent": ((1., 0., 0.), False),
    "instant_full": ((.5, .25, .25), True),
    "no_kl": ((2./3., 0., 1./3.), False),
    "no_gradient": ((2./3., 1./3., 0.), False),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_source(directory, batch):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = RunConfig.from_dict(manifest["config"])
    if (manifest.get("config_digest") != cfg.digest() or
            manifest.get("status") != "completed" or
            manifest.get("code_fingerprint") != source_fingerprint() or
            manifest.get("evaluation_split") != "validation" or
            cfg.stream.batch_size != batch or cfg.stream.scenario != "stationary" or
            cfg.detector.mode != "proposal_cusum" or cfg.detector.enabled or
            cfg.diffusion.mode != "none" or cfg.bgd.backend != "original"):
        raise ValueError("Requires original-BGD, detector-disabled stationary validation traces")
    rows = [json.loads(x) for x in (directory / "prequential.jsonl").read_text().splitlines() if x]
    if len(rows) != cfg.stream.total_steps or any(
            row["step"] != i for i, row in enumerate(rows, 1)):
        raise ValueError("Stationary run trace is incomplete")
    return rows


def freeze_file(path, payload):
    path = Path(path)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Frozen policy artifact differs: " + str(path))
    if not path.exists():
        with path.open("x") as file:
            file.write(encoded)


def freeze_alternatives(primary_cal, primary_audit, threshold_dirs, audit_dirs, root):
    """Freeze five separately threshold-selected and passively audited controllers."""
    original = json.loads(Path(primary_cal).read_text())
    audit = json.loads(Path(primary_audit).read_text())
    if (original.get("code_fingerprint") != source_fingerprint() or
            not original.get("threshold_calibration", {}).get("calibrated") or
            not audit.get("passed") or
            audit.get("frozen_calibration_sha256") != sha(primary_cal)):
        raise ValueError("First pass full original CUSUM threshold and passive audits")
    if len(threshold_dirs) != 3 or len(audit_dirs) != 2:
        raise ValueError("Require 3 threshold-selection and 2 independent audit streams")
    normalizer_sources = {str(Path(x["run_dir"]).resolve()) for x in original["sources"]}
    threshold_sources = {str(Path(x).resolve()) for x in threshold_dirs}
    audit_sources = {str(Path(x).resolve()) for x in audit_dirs}
    if (len(threshold_sources) != 3 or len(audit_sources) != 2 or
            normalizer_sources & threshold_sources or
            normalizer_sources & audit_sources or
            threshold_sources & audit_sources):
        raise ValueError("Reference, selection and audit partitions overlap")
    batch = original["stationary_reference_protocol"]["stream"]["batch_size"]
    selection_runs = [read_source(x, batch) for x in threshold_dirs]
    audit_runs = [read_source(x, batch) for x in audit_dirs]
    frozen_paths = {}
    for name, (weights, immediate) in POLICIES.items():
        signal_policy = dict(original["signal_policy"])
        signal_policy["cusum_weights"] = list(weights)
        signal_policy["cusum_instantaneous"] = immediate
        detector = DetectorConfig(**{k: v for k, v in signal_policy.items()
                                     if v is not None})
        threshold = fit_disjoint_cusum_thresholds(
            selection_runs, original["calibration"], detector,
            target_false_alarms_per_1000=original[
                "threshold_calibration"]["target_false_alarms_per_1000"],
            max_stationary_active_fraction=original[
                "threshold_calibration"]["max_stationary_active_fraction"])
        threshold["sources"] = [
            {"run_dir": str(Path(x).resolve()),
             "trace_sha256": sha(Path(x) / "prequential.jsonl")}
            for x in threshold_dirs]
        variant = dict(original)
        variant["signal_policy"] = signal_policy
        variant["threshold_calibration"] = threshold
        variant["source_policy_reweighting"] = {
            "original_sha256": sha(primary_cal),
            "claim": "Detector disabled and Q zero in all fit/holdout source runs",
            "not_certified": "Active closed-loop stationary feedback for alternative controller",
        }
        cal_path = Path(root) / (name + "_cusum.json")
        freeze_file(cal_path, variant)
        selection = threshold["selected"]
        active = replace(detector, enabled=True, mode="proposal_cusum",
            calibration=original["calibration"],
            cusum_kappa=selection["cusum_kappa"], cusum_low=selection["cusum_low"],
            cusum_high=selection["cusum_high"])
        measures = [replay_stationary_alarm_rate(rows, active) for rows in audit_runs]
        alarms = sum(x["alarms"] for x in measures)
        eligible = sum(x["eligible_steps"] for x in measures)
        occupancy = sum(x["active_steps"] for x in measures) / eligible
        fpr = alarms * 1000.0 / eligible
        passed = (fpr <= threshold["target_false_alarms_per_1000"] and
                  occupancy <= threshold["max_stationary_active_fraction"])
        proof = {
            "method": "independent_cusum_stationary_audit",
            "passed": bool(passed),
            "claim_scope": "Independent PASSIVE stationary audit, not an active feedback audit",
            "code_fingerprint": source_fingerprint(),
            "frozen_calibration_sha256": sha(cal_path),
            "audited_run_count": len(audit_runs),
            "steps": sum(map(len, audit_runs)),
            "eligible_steps": eligible, "alarms": alarms,
            "empirical_false_alarms_per_1000": fpr,
            "stationary_active_fraction": occupancy,
            "sources": [
                {"run_dir": str(Path(p).resolve()), "measured": measurement,
                 "trace_sha256": sha(Path(p)/"prequential.jsonl")}
                for p, measurement in zip(audit_dirs, measures)
            ],
        }
        proof_path = Path(root) / (name + "_passive_audit.json")
        freeze_file(proof_path, proof)
        if not passed:
            raise RuntimeError("Alternative detector failed independent passive audit: " + name)
        frozen_paths[name] = (cal_path, proof_path)
    return frozen_paths
