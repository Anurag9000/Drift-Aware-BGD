"""Follow-up safeguards must not silently change original equations."""
from dataclasses import replace
import pytest
import torch
from drift_aware_bgd.config import BGDConfig, DiffusionConfig, DetectorConfig, RunConfig
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM

def opt():
    o = DiagonalBGD(torch.nn.Linear(2,1,bias=False), BGDConfig(std_init=.1,mc_samples=1))
    o.std["weight"][0,0] = .001
    return o

def test_relative_discount_and_lifetime_budget_survive_checkpoint():
    o = opt()
    c = DiffusionConfig(mode="proposal_selective",strength=.5,min_gate=.1,
        max_precision_discount=.1,max_cumulative_variance_ratio=.05)
    initial_total = sum(float(x.double().sum()) for x in o.initial_variance.values())
    for _ in range(20):
        before = o.std["weight"].square().clone()
        report = o.apply_diffusion(c,1.)
        assert report["precision_discount_max"] <= .1000001
        assert torch.all(o.std["weight"].square() >= before-1e-10)
    assert o.cumulative_diffusion <= .05*initial_total+1e-9
    restored = opt()
    restored.load_state_dict(o.state_dict())
    restored.apply_diffusion(c,1.)
    assert restored.cumulative_diffusion <= .05*initial_total+1e-9

def test_prior_ceiling_never_shrinks_existing_posterior():
    o=opt()
    o.std["weight"][0,1]=.3
    before=o.std["weight"].clone()
    o.apply_diffusion(DiffusionConfig(mode="proposal_global",strength=1,
        max_prior_variance_ratio=1),1)
    assert o.std["weight"][0,1] == before[0,1]
    assert o.std["weight"][0,0] <= .1000001

def test_opt_in_windup_and_leak():
    base=DetectorConfig(mode="proposal_cusum",enabled=True,warmup_steps=0,
        calibration={k:{"median":0.,"mad":0.,"scale_floor":1.} for k in ("surprise","kl","conflict")},
        cusum_weights=(1.,0.,0.),cusum_kappa=.5,cusum_low=1,cusum_high=3)
    original=ThreeSignalCUSUM(base)
    repaired=ThreeSignalCUSUM(replace(base,cusum_anti_windup=True,cusum_leak=.95))
    for _ in range(100):
        original.observe(5.); repaired.observe(5.)
    assert original.cusum==base.cusum_max
    assert repaired.cusum==base.cusum_high
    for _ in range(10):
        original.observe(0.); repaired.observe(0.)
    assert original.volatility==1 and repaired.volatility==0

def test_default_fields_do_not_change_legacy_serialization():
    c=RunConfig()
    p=c.as_dict()
    assert "cusum_leak" not in p["detector"]
    assert "max_precision_discount" not in p["diffusion"]
    assert RunConfig.from_dict(p).digest()==c.digest()


def test_exhausted_budget_is_bitwise_noop():
    o=opt()
    before=o.std["weight"].clone()
    o.apply_diffusion(DiffusionConfig(mode="proposal_global",strength=1,
        max_cumulative_variance_ratio=0),1)
    assert torch.equal(o.std["weight"],before)
