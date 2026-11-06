"""Fail-closed configuration validation for reproducible research."""
from dataclasses import replace
from math import inf,nan
import pytest
from drift_aware_bgd.config import (ModelConfig, BGDConfig, DetectorConfig,
                                    DiffusionConfig, StreamConfig, RunConfig)

@pytest.mark.parametrize("change", [
    ("std_init",nan),("mean_eta",inf),("point_lr",nan),
    ("mc_samples",1.5),("prediction_samples",0),
    ("optimizer","fictitious")
])
def test_optimizer_config_rejects_invalid_values(change):
    name,value=change
    with pytest.raises((ValueError,TypeError)):
        replace(BGDConfig(),**{name:value}).validate()

@pytest.mark.parametrize("change", [
    ("strength",nan),("constant_level",inf),("min_gate",nan),
    ("rate_gain",-1),("max_std_multiplier",nan),("mode","nonexistent")
])
def test_diffusion_rejects_invalid_values(change):
    name,value=change
    with pytest.raises((ValueError,TypeError)):
        replace(DiffusionConfig(),**{name:value}).validate()

@pytest.mark.parametrize("change", [
    ("scenario","unknown"),("ramp","unknown"),("severity","unknown"),
    ("name","unknown"),("ramp_power",nan),("paper_beta",inf),
    ("total_steps",1.5),("chunk_steps",0)
])
def test_stream_rejects_invalid_values(change):
    name,value=change
    with pytest.raises((ValueError,TypeError)):
        replace(StreamConfig(),**{name:value}).validate()

def test_roundtrip_valid_config():
    cfg=RunConfig()
    cfg.validate()
    assert RunConfig.from_dict(cfg.as_dict())==cfg
    assert RunConfig.from_dict(cfg.as_dict()).digest()==cfg.digest()

def test_negative_run_seed_fails():
    with pytest.raises(ValueError):
        replace(RunConfig(),seed=-1).validate()
