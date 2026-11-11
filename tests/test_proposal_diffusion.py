"""Proposal-exact selective, global and constant predictive-prior diffusion."""
import pytest
import torch
from drift_aware_bgd.config import BGDConfig, DiffusionConfig
from drift_aware_bgd.optim import DiagonalBGD


def optimizer():
    m = torch.nn.Linear(2, 1, bias=False)
    o = DiagonalBGD(m, BGDConfig(std_init=0.1, mc_samples=1))
    with torch.no_grad():
        o.std["weight"][0, 0] = 0.02
    return o


def test_selective_gate_and_cap_match_formula():
    o = optimizer()
    c = DiffusionConfig(mode="proposal_selective", strength=2.0,
                        min_gate=0.05, max_added_variance_ratio=0.3)
    old = o.std["weight"].square().clone()
    o.apply_diffusion(c, 0.8)
    q = o.std["weight"].square() - old
    # Param 0: ratio .0004/.01=.04 -> floor .05; Q=.01*.08
    # Param 1: ratio=1 -> cap .3; Q=.01*.3
    torch.testing.assert_close(q, torch.tensor([[0.0008, 0.003]]), atol=1e-8, rtol=1e-5)


def test_diffusion_zero_leaves_original_posterior_exact():
    o = optimizer()
    old = o.std["weight"].clone()
    o.apply_diffusion(DiffusionConfig(mode="proposal_selective", strength=10), 0.0)
    assert torch.equal(o.std["weight"], old)


def test_no_total_posterior_cap():
    o = optimizer()
    c = DiffusionConfig(mode="proposal_constant", strength=1.0,
                        constant_level=1.0, max_added_variance_ratio=0.5)
    for _ in range(10):
        o.apply_diffusion(c, 0.0)
    assert o.std["weight"][0, 1].square() > 0.01 * (2**2)


def test_global_allocation_is_uniform_in_relative_initial_variance():
    o = optimizer()
    c = DiffusionConfig(mode="proposal_global", strength=0.1,
                        max_added_variance_ratio=1)
    before = o.std["weight"].square().clone()
    o.apply_diffusion(c, 0.5)
    q = o.std["weight"].square() - before
    torch.testing.assert_close(q, torch.full_like(q, 0.0005), atol=2e-8, rtol=1e-4)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 1.01])
def test_invalid_volatility_rejected(value):
    with pytest.raises((ValueError, FloatingPointError)):
        optimizer().apply_diffusion(DiffusionConfig(mode="proposal_selective"), value)
