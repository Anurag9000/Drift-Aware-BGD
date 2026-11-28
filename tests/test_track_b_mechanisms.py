from dataclasses import replace
import math
import torch
import pytest
from drift_aware_bgd.config import RunConfig, StreamConfig, BGDConfig
from drift_aware_bgd.track_b_mechanisms import (
    corrupt_labels, corruption_count, domain_labels, TrackBDiagnosticBGD, training_draw,
)
from drift_aware_bgd.gaussian_benchmark import domain_offset, gaussian_joint_kl_tv


def test_default_legacy_identity_and_nondefault_roundtrip():
    base = RunConfig()
    assert not any(k.startswith("track_b_") for k in base.as_dict()["bgd"])
    assert not any(k.startswith("track_b_") for k in base.as_dict()["stream"])
    cfg = replace(base, bgd=replace(base.bgd, backend="original", track_b_variant="frozen_std"),
                  diffusion=replace(base.diffusion, mode="none"))
    assert RunConfig.from_dict(cfg.as_dict()) == cfg
    assert cfg.digest() != base.digest()


def test_label_corruption_counter_and_clean_restoration():
    cfg = StreamConfig(scenario="stationary", transition_steps=0, total_steps=100,
                       track_b_label_rate=1., track_b_label_start=10, track_b_label_steps=4)
    cfg.validate()
    labels = torch.arange(10).repeat(3)
    assert torch.equal(corrupt_labels(cfg, labels, 9)[0], labels)
    out, count = corrupt_labels(cfg, labels, 10)
    assert count == corruption_count(cfg, 10, len(labels)) == len(labels)
    assert torch.all(out != labels)
    assert torch.equal(out, corrupt_labels(cfg, labels, 10)[0])
    assert torch.equal(corrupt_labels(cfg, labels, 14)[0], labels)


def test_gaussian_nuisance_and_conditional_distance():
    cfg = StreamConfig(name="gaussian", track_b_gaussian_kind="nuisance_covariate")
    cfg.validate()
    offset = domain_offset(cfg, 4)
    assert torch.count_nonzero(offset[:10]) == 0
    assert offset[10] != 0
    conditional = replace(cfg, track_b_gaussian_kind="conditional_cycle")
    assert torch.count_nonzero(domain_offset(conditional, 4)) == 0
    labels = torch.arange(10)
    assert torch.equal(domain_labels(conditional, labels, 1), (labels+1)%10)
    expected = math.erf(conditional.gaussian_class_separation/(2*conditional.gaussian_std))
    assert gaussian_joint_kl_tv(conditional, 0, 1)["joint_total_variation"] == pytest.approx(expected)


@pytest.mark.parametrize("variant", ["frozen_std","uniform_mean","mean_only"])
def test_mechanism_update(variant):
    model = torch.nn.Linear(2,1,bias=False)
    cfg = BGDConfig(backend="original", mc_samples=2, mean_eta=.1,
                    track_b_variant=variant)
    opt = TrackBDiagnosticBGD(model,cfg)
    n, _ = opt.parameters[0]
    opt.std[n].copy_(torch.tensor([[.1,.2]]))
    previous = opt.mean[n].clone()
    std = opt.std[n].clone()
    opt.acc_g[n].fill_(2.)
    opt.acc_h[n].fill_(2.)
    opt.mc_taken = 2
    opt.step()
    expected = std.square().mean() if variant=="uniform_mean" else std.square()
    torch.testing.assert_close(opt.mean[n],previous-.1*expected)
    if variant=="uniform_mean":
        assert torch.all(opt.std[n] < std)
    else:
        torch.testing.assert_close(opt.std[n],std)
    assert opt.mc_taken==0


def test_antithetic_training_pairs():
    model = torch.nn.Linear(2,1)
    cfg = BGDConfig(backend="original", mc_samples=2, track_b_sampling="antithetic")
    from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter
    opt = OriginalBGDAdapter(model,cfg)
    rng = torch.Generator().manual_seed(3)
    e0 = training_draw(opt,rng,0,None)
    e1 = training_draw(opt,rng,1,e0)
    for n in e0:
        torch.testing.assert_close(e0[n],-e1[n])
