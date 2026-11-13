"""Exploratory EMA detector calibration on STATIONARY TRAINING-stream NLLs.

A reference run may use evaluation_split='validation', but that controls its
PERIODIC EVALUATOR, not the source of prequential.jsonl: the loss trace
comes from online training minibatches. This is NOT an independent held-out
validation-example calibration. Use the source-first multi-seed stationary
CUSUM calibration/audit for the confirmatory proposal protocol.
No distribution-shift oracle is consulted.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import math
from .config import RunConfig, DetectorConfig
from .detector import VolatilityDetector
from .experiments import validate_run


def calibration_protocol(config: RunConfig) -> dict:
    stream = config.stream
    return {
        "dataset": stream.name,
        "num_domains": stream.num_domains,
        "batch_size": stream.batch_size,
        "severity": stream.severity,
        "validation_size": stream.validation_size,
        "model": config.model.__dict__,
        "prediction_samples": config.bgd.prediction_samples,
    }


def _replay_false_alarms(rows: list[dict], config: DetectorConfig) -> tuple[int,int]:
    d = VolatilityDetector(config)
    count=0
    previous_gradient_conflict = None
    for row in rows:
        # Training records post-update gradient conflict at t. The causal
        # detector sees this evidence at t+1, never at t.
        if config.use_gradient_conflict:
            d.last_conflict = previous_gradient_conflict
        if d.observe(float(row["prequential_nll"])).alarm:
            count += 1
        previous_gradient_conflict = row.get("gradient_conflict")
    eligible = max(0,len(rows)-config.warmup_steps)
    return count,eligible


def fit_stationary_detector(run_dirs: list[str | Path], *,
                            output: str | Path,
                            target_false_alarms_per_1000: float = 1.0,
                            factors=(0.5,0.75,1.0,1.5,2.0,3.0,4.0),
                            min_observations: int = 1000) -> dict:
    if not run_dirs:
        raise ValueError("At least one stationary validation run is required")
    if not math.isfinite(target_false_alarms_per_1000) or (
            target_false_alarms_per_1000 < 0):
        raise ValueError("False-alarm target must be finite and nonnegative")
    if min_observations < 1:
        raise ValueError("Require positive minimum reference observations")
    if not factors or any(not math.isfinite(x) or x <= 0 for x in factors):
        raise ValueError("Threshold factors must be positive finite values")

    loss_traces = []
    source_refs = []
    common_protocol = None
    detector = None
    for item in run_dirs:
        root = Path(item)
        audit = validate_run(root)
        if not audit["valid"]:
            raise ValueError(f"Reference run not scientifically validated: {root}: {audit}")
        manifest = json.loads((root/"manifest.json").read_text())
        cfg = RunConfig.from_dict(manifest["config"])
        if manifest["evaluation_split"] != "validation":
            raise ValueError("Detector calibration must use validation-split traces")
        if cfg.stream.scenario not in {"stationary","stationary_chunks"}:
            raise ValueError("Detector calibration requires a true stationary control")
        if cfg.diffusion.mode != "none" or cfg.bgd.optimizer != "bgd":
            raise ValueError("Detector calibration requires unmodified BGD predictions")
        protocol = calibration_protocol(cfg)
        if common_protocol is not None and protocol != common_protocol:
            raise ValueError("Mixed reference protocols are not comparable")
        common_protocol = protocol
        if detector is not None and cfg.detector != detector:
            raise ValueError("Reference detector configurations disagree")
        detector = cfg.detector
        raw = (root/"prequential.jsonl").read_bytes()
        rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        if any(not math.isfinite(float(r["prequential_nll"])) for r in rows):
            raise ValueError("Nonfinite reference surprise")
        if cfg.detector.use_gradient_conflict and any(
                "gradient_conflict" not in r for r in rows):
            raise ValueError("Missing causal gradient-conflict trace")
        loss_traces.append(rows)
        source_refs.append({"run_directory":str(root),
                            "sha256_prequential":hashlib.sha256(raw).hexdigest(),
                            "config_digest":manifest["config_digest"],
                            "total_steps":len(rows)})
    if detector is None:
        raise AssertionError("Detector config not initialized")
    if not detector.enabled:
        raise ValueError("Cannot calibrate a disabled detector")
    observed = sum(max(0,len(losses)-detector.warmup_steps) for losses in loss_traces)
    if observed < min_observations:
        raise ValueError(f"Insufficient stationary observations after warmup: {observed}")

    candidates=[]
    for factor in sorted(set(factors)):
        cfg = replace(
            detector,
            fast_low=detector.fast_low*factor,
            fast_high=detector.fast_high*factor,
            persistent_low=detector.persistent_low*factor,
            persistent_high=detector.persistent_high*factor,
        )
        cfg.validate()
        alarms, steps = 0, 0
        for losses in loss_traces:
            found,eligible = _replay_false_alarms(losses,cfg)
            alarms+=found
            steps+=eligible
        fpr=1000*alarms/steps
        candidates.append({"threshold_factor":factor,
                           "false_alarms_per_1000":fpr,
                           "false_alarms":alarms,
                           "stationary_steps":steps,
                           "detector":asdict(cfg)})
    admissible=[candidate for candidate in candidates
                if candidate["false_alarms_per_1000"] <= target_false_alarms_per_1000]
    if not admissible:
        raise RuntimeError("No detector threshold setting met stationary false-alarm target")
    # Prefer the most sensitive admissible detector, not a threshold selected
    # by examining test transitions or future task labels.
    selected=admissible[0]
    report={
        "calibration_kind":"stationary_training_stream_false_alarm",
        "split":"validation",
        "calibration_observation_source":"training_stream_prequential_nll",
        "uses_heldout_validation_examples":False,
        "independent_example_holdout":False,
        "protocol":common_protocol,
        "target_false_alarms_per_1000":target_false_alarms_per_1000,
        "selected_factor":selected["threshold_factor"],
        "detector":selected["detector"],
        "selected_stationary_fpr":selected["false_alarms_per_1000"],
        "candidate_results":candidates,
        "reference_sources":source_refs,
        "limitations":("Exploratory stationary TRAINING-stream rate only: the "
                       "validation flag refers to separate periodic evaluations. "
                       "It is not independent validation-example calibration and "
                       "provides no out-of-sample false-alarm guarantee."),
    }
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report


def load_detector_calibration(path: str | Path, target: RunConfig) -> DetectorConfig:
    report=json.loads(Path(path).read_text())
    if report.get("calibration_kind") != "stationary_training_stream_false_alarm":
        raise ValueError("Not a provenance-explicit stationary EMA calibration")
    if report.get("split") != "validation":
        raise ValueError("Test-evaluation runs cannot select detector thresholds")
    if (report.get("calibration_observation_source") !=
            "training_stream_prequential_nll" or
            report.get("uses_heldout_validation_examples") is not False):
        raise ValueError("Ambiguous calibration observation provenance")
    if target.detector.mode != "ema":
        raise ValueError("Exploratory EMA thresholds cannot replace CUSUM calibration")
    if report.get("protocol") != calibration_protocol(target):
        raise ValueError("Detector calibration dataset/model protocol mismatch")
    cfg=DetectorConfig(**report["detector"])
    cfg.validate()
    return cfg
