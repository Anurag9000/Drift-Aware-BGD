"""Passive drift detectors scored on immutable prequential predictions."""
from pathlib import Path
import json
from .config import RunConfig, DetectorConfig
from .detector import VolatilityDetector
from .metrics import detection_metrics
from .schedule import BalancedSchedule

class PageHinkley:
    """One-sided change-in-mean sequential detector."""
    def __init__(self, delta=0.01, threshold=10.0, cooldown=30):
        if delta < 0 or threshold <= 0 or cooldown < 0:
            raise ValueError("Invalid Page-Hinkley configuration")
        self.delta, self.threshold, self.cooldown = delta, threshold, cooldown
        self.count, self.mean, self.cumulative, self.last_alarm = 0, 0.0, 0.0, -10**12

    def update(self, value):
        self.count += 1
        self.mean += (value-self.mean)/self.count
        self.cumulative = max(0.0, self.cumulative+value-self.mean-self.delta)
        if self.cumulative > self.threshold and self.count-self.last_alarm > self.cooldown:
            self.last_alarm = self.count
            self.cumulative = 0.0
            return True
        return False

class ADWIN:
    """Faithful published-method adapter; require River, do not approximate silently."""
    def __init__(self, delta=0.002):
        try:
            from river.drift import ADWIN as RiverADWIN
        except ImportError as exc:
            raise ImportError("Install river for the ADWIN baseline") from exc
        self.instance = RiverADWIN(delta=delta)

    def update(self, value):
        self.instance.update(value)
        return bool(self.instance.drift_detected)

def replay_passive(run_dir, *, detector, detector_cfg=None,
                   ph_delta=0.01, ph_threshold=10.0, adwin_delta=0.002):
    root = Path(run_dir)
    config = RunConfig.from_dict(json.loads((root/"manifest.json").read_text())["config"])
    rows = [json.loads(line) for line in (root/"prequential.jsonl").read_text().splitlines()
            if line.strip()]
    if not rows or [r["step"] for r in rows] != list(range(1,len(rows)+1)):
        raise ValueError("Incomplete or invalid prequential trace")
    if detector == "page_hinkley":
        instance = PageHinkley(delta=ph_delta, threshold=ph_threshold)
    elif detector == "adwin":
        instance = ADWIN(delta=adwin_delta)
    elif detector == "volatility":
        instance = VolatilityDetector(detector_cfg or config.detector)
    else:
        raise ValueError("Unknown passive detector")
    alarms = []
    for row in rows:
        value = float(row["prequential_nll"])
        alarm = (instance.observe(value).alarm if detector == "volatility"
                 else instance.update(value))
        if alarm:
            alarms.append(row["step"])
    # Hidden environment truth is consulted only after the alarm sequence is fixed.
    truth = BalancedSchedule(config.stream).transitions()
    return {"detector": detector, "alarms": alarms, "run_dir": str(root),
            "metrics": detection_metrics(alarms, truth, len(rows)),
            "oracle_used_for_detection": False}
