from dataclasses import replace
from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.detector import VolatilityDetector
from drift_aware_bgd.metrics import detection_metrics, evaluate_retention


def test_stationary_detector():
    cfg = DetectorConfig(warmup_steps=10)
    detector = VolatilityDetector(cfg)
    events = [detector.observe(1.0) for _ in range(100)]
    assert not any(e.alarm for e in events)
    assert all(e.volatility == 0.0 for e in events)


def test_sustained_change_alarm_and_decay():
    cfg = DetectorConfig(warmup_steps=5, fast_decay=0.4,
                         persistent_decay=0.6, fast_low=0.05,
                         fast_high=0.2, persistent_low=0.03,
                         persistent_high=0.2, alarm_high=0.5,
                         alarm_low=0.15, alarm_consecutive=1,
                         quiet_consecutive=2)
    detector = VolatilityDetector(cfg)
    for k in range(5):
        detector.observe(1.0 + 0.01*k)
    alarms = [detector.observe(5.0).alarm for _ in range(10)]
    assert any(alarms)
    assert sum(alarms) == 1


def test_detection_scoring():
    result = detection_metrics([12, 50, 60], [
        {"index": 0, "start": 10, "end": 20},
        {"index": 1, "start": 40, "end": 45}], 100, tolerance=5)
    assert result["matched"] == 2
    assert result["false_alarms"] == 1
    assert result["recall"] == 1.0


def test_retention_non_oracle_reference():
    rows = [{"step": 2, "accuracies": [0.8, 0.3]},
            {"step": 4, "accuracies": [0.6, 0.7]},
            {"step": 6, "accuracies": [0.5, 0.9]}]
    result = evaluate_retention(rows, [2, 4], 2)
    assert abs(result["mean_final_forgetting"] - 0.3) < 1e-8
    assert abs(result["mean_bwt"] + 0.3) < 1e-8
