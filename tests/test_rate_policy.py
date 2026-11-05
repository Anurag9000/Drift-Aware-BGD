from dataclasses import replace
import torch
from drift_aware_bgd.config import RunConfig, DiffusionConfig, DetectorConfig
from drift_aware_bgd.detector import VolatilityDetector
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.experiments import planned_configs

def test_rate_policy_is_distinct_from_selective():
    cfg=RunConfig()
    jobs=planned_configs(cfg,stage="rate_policy",seeds=(41,))
    assert len(jobs)==15
    assert set(x.diffusion.mode for x in jobs)=={"none","selective","rate_selective"}

def test_rate_proxy_is_causal_and_nonnegative():
    cfg=DetectorConfig(warmup_steps=3,fast_decay=.4,persistent_decay=.8)
    d=VolatilityDetector(cfg)
    for x in (1.0,1.1,1.0,1.0):
        d.observe(x)
    out=d.observe(4.0)
    assert out.rate_proxy >= 0
    assert out.active_duration >= 0
    assert isinstance(out.acceleration_proxy,float)

def test_rate_gain_configuration():
    with __import__("pytest").raises(ValueError):
        DiffusionConfig(mode="rate_selective",rate_gain=-1).validate()
