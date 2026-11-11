"""Three-signal CUSUM: causal lag, independent calibration and state."""
import copy
import pytest
import torch
from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM


CAL = {k: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
       for k in ("surprise", "kl", "conflict")}


def config(**kwargs):
    args = {"mode": "proposal_cusum", "calibration": copy.deepcopy(CAL),
            "cusum_weights": (1.0, 0.0, 0.0), "cusum_kappa": 0.0,
            "cusum_low": 0.0, "cusum_high": 1.0}
    args.update(kwargs)
    return DetectorConfig(**args)


def test_requires_frozen_stationary_reference():
    with pytest.raises(ValueError):
        ThreeSignalCUSUM(DetectorConfig(mode="proposal_cusum"))


def test_sustained_surprise_accumulates_and_zero_drift_decays():
    d = ThreeSignalCUSUM(config(cusum_kappa=0.2))
    for _ in range(6):
        d.observe(2.0)
    assert d.volatility == 1.0
    assert d.active
    for _ in range(40):
        d.observe(0.0)
    assert d.volatility == 0.0
    assert not d.active


def test_current_kl_is_used_only_on_next_batch():
    d = ThreeSignalCUSUM(config(cusum_weights=(0.0, 1.0, 0.0)))
    first = d.observe(0.0)
    assert first.volatility == 0.0
    d.update_posterior_kl(8.0)
    assert d.volatility == 0.0
    next_step = d.observe(0.0)
    assert next_step.volatility > 0.0


def test_gradient_conflict_uses_previous_completed_update():
    d = ThreeSignalCUSUM(config(cusum_weights=(0.0, 0.0, 1.0)))
    d.observe(0.0)
    d.update_gradient({"weight": torch.tensor([1.0, 0.0])})
    assert d.last_conflict is None
    d.update_gradient({"weight": torch.tensor([0.0, 1.0])})
    assert d.last_conflict is not None
    assert d.volatility == 0.0
    d.observe(0.0)
    assert d.volatility > 0.0


def test_resume_restores_detector_exactly():
    d = ThreeSignalCUSUM(config())
    d.observe(2.0)
    d.update_posterior_kl(1.0)
    d.update_gradient({"x": torch.tensor([1.0, 0.0])})
    state = copy.deepcopy(d.state_dict())
    e = ThreeSignalCUSUM(config())
    e.load_state_dict(state)
    assert d.observe(1.0) == e.observe(1.0)
    assert d.update_gradient({"x": torch.tensor([0.0, 1.0])}) == e.update_gradient(
        {"x": torch.tensor([0.0, 1.0])})


def test_disabled_detector_gives_no_oracle_like_signal():
    d = ThreeSignalCUSUM(DetectorConfig(mode="proposal_cusum", enabled=False))
    d.update_posterior_kl(3.0)
    r = d.observe(9.0)
    assert r.volatility == 0.0 and not r.alarm
