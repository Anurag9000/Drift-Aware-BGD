"""Regression tests for B/C scientific-semantics repairs.

These tests protect against reintroducing the incorrect forgetting equation
or silently substituting a batch-mean gradient for the original summed loss.
"""
from __future__ import annotations

from dataclasses import replace
import pytest
import torch

from drift_aware_bgd.config import RunConfig, BGDConfig, DiffusionConfig
from drift_aware_bgd.metrics import evaluate_retention
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.training import bgd_train_step


def test_eq20_uses_best_post_acquisition_not_reference():
    rows = [
        {"step": 0, "accuracies": [.1, .1]},
        {"step": 1, "accuracies": [.6, .2]},
        {"step": 2, "accuracies": [.95, .7]},
        {"step": 3, "accuracies": [.7, .8]},
    ]
    result = evaluate_retention(rows, [1, 2], 2)
    old = result["per_domain"][0]
    assert old["peak_accuracy"] == pytest.approx(.95)
    assert old["final_forgetting"] == pytest.approx(.25)
    assert old["reference_to_final_forgetting"] == pytest.approx(0)
    assert result["mean_final_forgetting"] == pytest.approx(.25)
    assert result["mean_reference_to_final_forgetting"] == pytest.approx(0)
    assert result["final_forgetting_definition"].startswith("eq20")


@pytest.mark.parametrize("reduction", ("sum", "mean"))
def test_gradient_reduction_is_an_explicit_serialized_protocol(reduction):
    cfg = replace(RunConfig(), bgd=replace(BGDConfig(), gradient_reduction=reduction))
    restored = RunConfig.from_dict(cfg.as_dict())
    assert restored.bgd.gradient_reduction == reduction
    assert restored.digest() == cfg.digest()


def test_gradient_reduction_rejects_unregistered_protocol():
    with pytest.raises(ValueError):
        BGDConfig(gradient_reduction="arbitrary").validate()


def test_batch_gradient_scale_explicitly_matches_source_sum():
    inputs = torch.tensor([[1.0], [2.0], [-3.0], [4.0]])
    labels = torch.tensor([0, 1, 0, 1])
    init = torch.nn.Linear(1, 10, bias=False)
    results = {}
    for reduction in ("sum", "mean"):
        net = torch.nn.Linear(1, 10, bias=False)
        net.load_state_dict(init.state_dict())
        opt = DiagonalBGD(net, BGDConfig(
            mc_samples=1, std_init=.03, gradient_reduction=reduction))
        rng = torch.Generator().manual_seed(111)
        bgd_train_step(net, opt, inputs, labels, rng)
        results[reduction] = opt.last_g["weight"].clone()
    assert torch.allclose(results["sum"], 4 * results["mean"], rtol=1e-5, atol=1e-7)


def test_gate_protection_statistics_require_genuine_heterogeneity():
    layer = torch.nn.Linear(2, 1, bias=False)
    cfg = BGDConfig(mc_samples=1, std_init=.1)
    opt = DiagonalBGD(layer, cfg)
    with torch.no_grad():
        opt.std["weight"][0, 0] = .01
        opt.std["weight"][0, 1] = .1
    proof = opt.apply_diffusion(
        DiffusionConfig(mode="proposal_selective", strength=.01, min_gate=.05),
        1.0)
    assert proof["gate_protected_fraction"] == pytest.approx(.5)
    assert proof["gate_near_unit_fraction"] == pytest.approx(.5)
    assert proof["gate_at_floor_fraction"] >= 0
    report = opt.posterior_summary()
    assert report["plasticity_ratio_p10"] < report["plasticity_ratio_p90"]
