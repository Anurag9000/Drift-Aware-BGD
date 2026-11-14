"""Numerical golden tests for original diagonal BGD and VG-BGD process Q.

These are independent analytic scalar formulas, not a second optimizer
implementation or a comparison only between two implementations that
could share the same coding mistake.
"""
import math

import pytest
import torch

from drift_aware_bgd.config import BGDConfig,DiffusionConfig
from drift_aware_bgd.optim import DiagonalBGD


def _one_layer():
    model=torch.nn.Linear(2,1,bias=False,dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[.7,-.3]],dtype=torch.float64))
    cfg=BGDConfig(std_init=.2,mean_eta=1.5,
                  mc_samples=2,prediction_samples=1,min_std=1e-15)
    return model,DiagonalBGD(model,cfg)


def test_bgd_closed_form_mean_std_update_from_manual_mc_statistics():
    model,opt=_one_layer()
    name=next(iter(opt.mean))
    before=opt.mean[name].clone()
    g=torch.tensor([[1.,2.]],dtype=torch.float64)
    h=torch.tensor([[.5,-.5]],dtype=torch.float64)
    opt.acc_g[name].copy_(2*g)
    opt.acc_h[name].copy_(2*h)
    opt.mc_taken=2
    expected_mean=before-1.5*(.2**2)*g
    z=(.2*h)/2.
    expected_std=.2*torch.exp(-torch.asinh(z))
    opt.step()
    torch.testing.assert_close(opt.mean[name],expected_mean,rtol=0,atol=1e-14)
    torch.testing.assert_close(opt.std[name],expected_std,rtol=0,atol=1e-14)
    assert opt.mc_taken==0
    assert torch.equal(opt.acc_g[name],torch.zeros_like(g))
    assert torch.equal(opt.acc_h[name],torch.zeros_like(h))
    torch.testing.assert_close(opt.last_g[name],g,rtol=0,atol=0)
    torch.testing.assert_close(model.weight,opt.mean[name],rtol=0,atol=0)


def test_extreme_gradient_covariance_keeps_stable_positive_std():
    _,opt=_one_layer()
    name=next(iter(opt.mean))
    opt.acc_g[name].zero_()
    opt.acc_h[name].copy_(torch.tensor([[1e12,-1e10]],
                                          dtype=torch.float64)*2)
    opt.mc_taken=2
    opt.step()
    std=opt.std[name]
    assert bool(torch.isfinite(std).all())
    assert bool((std>0).all())
    assert std[0,0]<.2
    assert std[0,1]>.2


def test_proposal_selective_q_matches_exact_normalized_sigma_gate():
    model,opt=_one_layer()
    name=next(iter(opt.mean))
    with torch.no_grad():
        opt.std[name].copy_(torch.tensor([[.1,.2]],dtype=torch.float64))
    before_mean=opt.mean[name].clone()
    cfg=DiffusionConfig(mode="proposal_selective",
        strength=.01,min_gate=.05,max_added_variance_ratio=.5)
    observation=opt.apply_diffusion(cfg,volatility=.5)
    expected_q=torch.tensor([[.00005,.0002]],dtype=torch.float64)
    expected=torch.sqrt(torch.tensor([[.01,.04]],dtype=torch.float64)+expected_q)
    torch.testing.assert_close(opt.std[name],expected,rtol=0,atol=1e-14)
    torch.testing.assert_close(opt.mean[name],before_mean,rtol=0,atol=0)
    assert observation["added_variance_mean"]==pytest.approx(.000125)
    assert observation["mean_gate"]==pytest.approx(.625)
    assert observation["cap_fraction"]==0
    assert opt.cumulative_diffusion==pytest.approx(.00025)


def test_q_max_caps_increment_not_total_posterior_variance():
    _,opt=_one_layer()
    name=next(iter(opt.mean))
    with torch.no_grad():
        # Prior posterior variance already exceeds initial variance.
        opt.std[name].fill_(.3)
    cfg=DiffusionConfig(mode="proposal_global",strength=2.,
                        max_added_variance_ratio=.5)
    before=opt.std[name].square().clone()
    report=opt.apply_diffusion(cfg,volatility=1.)
    q=opt.std[name].square()-before
    torch.testing.assert_close(q,torch.full_like(q,.02),
                               rtol=0,atol=1e-14)
    assert report["cap_fraction"]==1.
    assert opt.cumulative_diffusion==pytest.approx(.04)
    assert opt.std[name].square().min().item()>.09


def test_none_and_zero_volatility_never_modify_posterior_or_q_accumulator():
    _,opt=_one_layer()
    state=opt.state_dict()
    for config,value in (
        (DiffusionConfig(mode="none"),1.),
        (DiffusionConfig(mode="proposal_selective"),0.),
    ):
        report=opt.apply_diffusion(config,volatility=value)
        assert report["added_variance_mean"]==0
        for key in ("mean","std"):
            for name in state[key]:
                assert torch.equal(getattr(opt,key)[name],state[key][name])
        assert opt.cumulative_diffusion==0.
