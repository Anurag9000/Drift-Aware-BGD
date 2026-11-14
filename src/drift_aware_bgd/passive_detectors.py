"""Passive, offline drift detectors scored on committed prequential predictions.

This module never reads hidden source domains before detector decisions.
The environment's scenario-specific change points are consulted only after
the complete alarm sequence has been generated.
"""
from __future__ import annotations
from pathlib import Path
import json
import math
from .config import RunConfig, DetectorConfig
from .detector import VolatilityDetector
from .metrics import detection_metrics
from .schedule import make_schedule
from .bayesian_changepoint import BayesianPredictiveReset


class PageHinkley:
    """One-sided Page-Hinkley-style change-in-mean monitor."""

    def __init__(self, delta=0.01, threshold=10.0, cooldown=30):
        if not all(math.isfinite(float(x)) for x in (delta, threshold)):
            raise ValueError("Page-Hinkley settings must be finite")
        if delta < 0 or threshold <= 0 or cooldown < 0:
            raise ValueError("Invalid Page-Hinkley configuration")
        self.delta, self.threshold, self.cooldown = delta, threshold, cooldown
        self.count, self.mean, self.cumulative, self.last_alarm = 0, 0.0, 0.0, -10**12

    def update(self, value):
        if not math.isfinite(float(value)):
            raise ValueError("Nonfinite Page-Hinkley observation")
        self.count += 1
        self.mean += (value-self.mean)/self.count
        self.cumulative = max(0.0, self.cumulative+value-self.mean-self.delta)
        if self.cumulative > self.threshold and self.count-self.last_alarm > self.cooldown:
            self.last_alarm = self.count
            self.cumulative = 0.0
            return True
        return False


class ADWIN:
    """Source-provided River ADWIN, never a simplified surrogate."""

    def __init__(self, delta=0.002):
        try:
            from river.drift import ADWIN as RiverADWIN
        except ImportError as exc:
            raise ImportError("Install river for the ADWIN baseline") from exc
        self.instance = RiverADWIN(delta=delta)

    def update(self, value):
        self.instance.update(value)
        return bool(self.instance.drift_detected)


def _replay_standard_volatility(instance, row, previous_conflict):
    if instance.cfg.use_gradient_conflict:
        # Gradient at t is computed AFTER labels and training; only that
        # gradient may inform prediction-time detection at t+1.
        instance.last_conflict = previous_conflict
    alarm = instance.observe(float(row["prequential_nll"])).alarm
    # Preserve the post-update conflict only for the subsequent observation.
    current_conflict = row.get("gradient_conflict", None)
    return alarm, current_conflict


def replay_passive(run_dir, *, detector, detector_cfg=None,
                   ph_delta=0.01, ph_threshold=10.0, adwin_delta=0.002,
                   bocpd_hazard=0.01, bocpd_threshold=0.5,
                   bocpd_prior_mean=1.0, bocpd_prior_scale=1.0,
                   bocpd_max_hypotheses=256):
    from .experiments import validate_run

    root = Path(run_dir)
    audit = validate_run(root)
    if not audit["valid"]:
        raise ValueError(f"Cannot score an incomplete/invalid scientific run: {audit['problems']}")
    manifest = json.loads((root/"manifest.json").read_text())
    config = RunConfig.from_dict(manifest["config"])
    rows = [json.loads(line) for line in (root/"prequential.jsonl").read_text().splitlines()
            if line.strip()]
    if (len(rows) != config.stream.total_steps or
            [r["step"] for r in rows] != list(range(1,len(rows)+1))):
        raise ValueError("Incomplete or invalid prequential trace")

    if detector == "page_hinkley":
        instance = PageHinkley(delta=ph_delta, threshold=ph_threshold)
    elif detector == "adwin":
        instance = ADWIN(delta=adwin_delta)
    elif detector == "bocpd":
        instance = BayesianPredictiveReset(
            hazard=bocpd_hazard,threshold=bocpd_threshold,
            prior_mean=bocpd_prior_mean,prior_beta=bocpd_prior_scale,
            max_hypotheses=bocpd_max_hypotheses)
    elif detector == "volatility":
        cfg = detector_cfg or config.detector
        if cfg.mode != "ema":
            raise ValueError(
                "Legacy passive volatility replay cannot stand in for a proposal CUSUM; "
                "use the proposal-specific detector evaluation protocol")
        instance = VolatilityDetector(cfg)
    else:
        raise ValueError("Unknown passive detector")

    alarms = []
    previous_conflict = None
    for row in rows:
        value = float(row["prequential_nll"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite immutable prediction trace")
        if detector == "volatility":
            alarm, previous_conflict = _replay_standard_volatility(
                instance, row, previous_conflict)
        else:
            alarm = instance.update(value)
        if alarm:
            alarms.append(row["step"])

    # Scenario-specific hidden truth enters ONLY the evaluator.
    truth = make_schedule(config.stream).transitions()
    return {
        "detector": detector,
        "alarms": alarms,
        "run_dir": str(root),
        "scenario": config.stream.scenario,
        "trace_config_digest": manifest["config_digest"],
        "trace_code_fingerprint": manifest["code_fingerprint"],
        "metrics": detection_metrics(alarms, truth, len(rows)),
        "oracle_used_for_detection": False,
        "detector_policy": (instance._policy() if detector == "bocpd" else None),
        "warning": ("This detector is evaluated passively against the existing "
                    "model trajectory, not as an independently adaptive online model"),
    }
