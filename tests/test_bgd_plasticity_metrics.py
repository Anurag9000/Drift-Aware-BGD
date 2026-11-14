"""Posterior plasticity measurements are diagnostics, not modified BGD steps."""
from dataclasses import replace
import math

import pytest
import torch

from drift_aware_bgd.config import BGDConfig
from drift_aware_bgd.optim import DiagonalBGD


def _posterior():
    model=torch.nn.Linear(3,2)
    opt=DiagonalBGD(model,BGDConfig(
        std_init=.2,mean_eta=2.,mc_samples=1,prediction_samples=1))
    return opt


def test_original_initial_variance_gives_plasticity_one():
    opt=_posterior()
    info=opt.posterior_summary()
    assert info["mean_posterior_variance"]==pytest.approx(.04)
    assert info["plasticity_ratio_mean"]==pytest.approx(1.)
    assert info["plasticity_ratio_median"]==pytest.approx(1.)
    assert info["plasticity_fraction_below_10pct"]==pytest.approx(0.)
    assert info["effective_mean_update_coeff_mean"]==pytest.approx(.08)
    expected=.5*math.log(2*math.pi*math.e*.04)
    assert info["posterior_entropy_nats_per_parameter"]==pytest.approx(expected)
    assert info["last_gradient_rms"]==pytest.approx(0.)


def test_posterior_contraction_reduces_effective_plasticity():
    opt=_posterior()
    with torch.no_grad():
        for std in opt.std.values():
            std.fill_(.04)
    info=opt.posterior_summary()
    assert info["plasticity_ratio_mean"]==pytest.approx(.04)
    assert info["plasticity_fraction_below_10pct"]==pytest.approx(1.)
    assert info["effective_mean_update_coeff_mean"]==pytest.approx(.0032)
    assert info["effective_mean_update_coeff_max"]==pytest.approx(.0032)
    assert all(v["plasticity_ratio_mean"]==pytest.approx(.04)
               for v in info["layer_std"].values())


def test_gradient_diagnostic_is_rms_over_all_trainable_coordinates():
    opt=_posterior()
    with torch.no_grad():
        for grad in opt.last_g.values():
            grad.fill_(3.)
    assert opt.posterior_summary()["last_gradient_rms"]==pytest.approx(3.)


def test_posterior_summary_never_mutates_update_state_or_tensors():
    opt=_posterior()
    before={k:v.detach().clone() for k,v in opt.mean.items()}
    std_before={k:v.detach().clone() for k,v in opt.std.items()}
    state=opt.state_dict()
    first=opt.posterior_summary()
    second=opt.posterior_summary()
    assert first==second
    assert all(torch.equal(v,before[k]) for k,v in opt.mean.items())
    assert all(torch.equal(v,std_before[k]) for k,v in opt.std.items())
    assert opt.mc_taken==state["mc_taken"]
