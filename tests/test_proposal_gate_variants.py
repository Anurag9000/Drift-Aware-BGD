"""Exploratory gate controls must preserve the frozen selective policy."""
from dataclasses import replace
import pytest
import torch
from drift_aware_bgd.config import DiffusionConfig
from drift_aware_bgd.prior_dynamics import apply_proposal_diffusion


class Tiny:
    def __init__(self):
        self.parameters=[("w",None)]
        self.std={"w":torch.tensor([.1,.5,.8,1.])}
        self.initial_variance={"w":torch.ones(4)}
        self.last_diffusion=0.
        self.cumulative_diffusion=0.


MODES=("proposal_selective","proposal_gate_power","proposal_gate_inverse",
       "proposal_gate_threshold","proposal_gate_tensorwise")


@pytest.mark.parametrize("mode",MODES)
def test_gate_variants_allocate_bounded_nonnegative_variance(mode):
    opt=Tiny()
    previous=opt.std["w"].square().clone()
    cfg=DiffusionConfig(mode=mode,strength=.2,max_added_variance_ratio=.5,
                        exponent=2,gate_threshold=.6,min_gate=.05)
    summary=apply_proposal_diffusion(opt,cfg,.8)
    q=opt.std["w"].square()-previous
    assert torch.isfinite(q).all()
    assert bool((q>=-1e-7).all())
    assert bool((q<=.5+1e-6).all())
    assert abs(float(q.mean())-summary["added_variance_mean"])<1e-6
    assert opt.cumulative_diffusion>0


def test_gate_controls_are_distinct_on_same_posterior():
    outcomes=[]
    for mode in MODES:
        opt=Tiny()
        previous=opt.std["w"].square().clone()
        apply_proposal_diffusion(opt,DiffusionConfig(
            mode=mode,strength=.2,exponent=2,gate_threshold=.6),.8)
        outcomes.append(tuple(round(y,5) for y in (
            opt.std["w"].square()-previous).tolist()))
    assert len(set(outcomes))==len(MODES)


def test_proposal_selective_ignores_experimental_gate_controls():
    a,b=Tiny(),Tiny()
    cfg=DiffusionConfig(mode="proposal_selective",strength=.2)
    apply_proposal_diffusion(a,cfg,.8)
    apply_proposal_diffusion(b,replace(cfg,exponent=4,gate_threshold=.95),.8)
    assert torch.equal(a.std["w"],b.std["w"])


def test_zero_volatility_changes_no_posterior():
    opt=Tiny()
    previous=opt.std["w"].clone()
    info=apply_proposal_diffusion(opt,DiffusionConfig(
        mode="proposal_gate_threshold"),0.)
    assert torch.equal(opt.std["w"],previous)
    assert info["added_variance_mean"]==0.


@pytest.mark.parametrize("threshold",[-.2,1.2,float("nan")])
def test_invalid_gate_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        DiffusionConfig(mode="proposal_gate_threshold",
                        gate_threshold=threshold).validate()
