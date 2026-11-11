"""Three-signal CUSUM independent validation FPR calibration."""
from dataclasses import replace
import pytest
from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.proposal_thresholds import (
    replay_stationary_alarm_rate, select_stationary_cusum_thresholds,
)


CAL = {key: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
       for key in ("surprise", "kl", "conflict")}


def config():
    return DetectorConfig(
        mode="proposal_cusum", enabled=True, calibration=CAL,
        cusum_weights=(1.0, 0.0, 0.0), cusum_kappa=0.1,
        cusum_low=1.0, cusum_high=3.0
    )


def constant_trace(n=1000, val=0.0):
    return [{"step": i+1, "prequential_nll": val,
             "lagged_posterior_kl": 0.0,
             "lagged_gradient_conflict": 0.0} for i in range(n)]


def test_stationary_zero_signal_has_zero_false_alarms():
    score = replay_stationary_alarm_rate(constant_trace(), config())
    assert score["false_alarms_per_1000"] == 0
    assert score["alarms"] == 0


def test_threshold_selection_meets_stated_budget():
    rows = constant_trace()
    for idx in (100, 300, 500, 700, 900):
        rows[idx]["prequential_nll"] = 20.0
    result = select_stationary_cusum_thresholds(
        rows, CAL, config(), target_false_alarms_per_1000=1,
        kappas=(0.2, 0.5, 2.0), highs=(3.0, 10.0, 50.0))
    assert result["calibrated"]
    assert result["selected"]["false_alarms_per_1000"] <= 1
    assert result["candidate_count"] == 9


def test_threshold_selection_rejects_invalid_budget():
    with pytest.raises(ValueError):
        select_stationary_cusum_thresholds(
            constant_trace(), CAL, config(),
            target_false_alarms_per_1000=-1)


def test_replay_rejects_missing_step():
    rows = constant_trace(3)
    rows[1]["step"] = 4
    with pytest.raises(ValueError, match="Non-contiguous"):
        replay_stationary_alarm_rate(rows, config())


def test_source_detector_must_be_enabled_and_calibrated():
    with pytest.raises(ValueError):
        replay_stationary_alarm_rate(
            constant_trace(), replace(config(), enabled=False))
