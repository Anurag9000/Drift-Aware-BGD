from dataclasses import replace
import pytest
from drift_aware_bgd.config import DetectorConfig, RunConfig
from drift_aware_bgd.null_detector import NullDetector


def test_plain_bgd_null_detector_has_zero_overhead_evidence():
    cfg = DetectorConfig(mode="off", enabled=False)
    detector = NullDetector(cfg)
    assert detector.observe(.8).volatility == 0
    assert not detector.observe(1.3).alarm
    assert detector.update_gradient({"unused":1}) is None
    assert detector.last_kl is None and detector.last_conflict is None
    assert detector.state_dict() == {"steps":2}
    clone = NullDetector(cfg)
    clone.load_state_dict(detector.state_dict())
    assert clone.state_dict() == detector.state_dict()
    with pytest.raises(FloatingPointError):
        detector.observe(float("nan"))


def test_off_mode_rejects_active_detection_and_adaptation():
    cfg = RunConfig()
    plain = replace(cfg, detector=replace(cfg.detector, mode="off", enabled=False))
    plain.validate()
    with pytest.raises(ValueError):
        replace(plain, detector=replace(plain.detector,enabled=True)).validate()
    with pytest.raises(ValueError):
        replace(plain,diffusion=replace(plain.diffusion, mode="uniform")).validate()
