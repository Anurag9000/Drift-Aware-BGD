"""Disentangle injected prior movement from ordinary BGD posterior update."""
from dataclasses import replace
import torch
import pytest
from drift_aware_bgd.config import BGDConfig, DetectorConfig, DiffusionConfig
from drift_aware_bgd.optim import DiagonalBGD


def test_pure_diffusion_moves_total_posterior_but_not_learning_only():
    model = torch.nn.Linear(2, 1, bias=False)
    opt = DiagonalBGD(model, BGDConfig(std_init=0.1, mc_samples=1))
    before = opt.copy_posterior()
    opt.apply_diffusion(DiffusionConfig(
        mode="proposal_global", strength=0.1,
        max_added_variance_ratio=0.5), volatility=1.0)
    prior_after_diffusion = opt.copy_posterior()
    assert opt.kl_from(before) > 0
    assert opt.kl_from(prior_after_diffusion) == pytest.approx(0.0, abs=1e-7)


def test_no_diffusion_has_no_spurious_kl():
    model = torch.nn.Linear(2, 1, bias=False)
    opt = DiagonalBGD(model, BGDConfig(std_init=0.1, mc_samples=1))
    before = opt.copy_posterior()
    opt.apply_diffusion(DiffusionConfig(mode="none"), 0)
    assert opt.kl_from(before) == pytest.approx(0.0, abs=1e-7)


def test_invalid_kl_basis_is_refused():
    cfg = DetectorConfig()
    with pytest.raises(ValueError):
        replace(cfg, kl_evidence_basis="noncausal").validate()
