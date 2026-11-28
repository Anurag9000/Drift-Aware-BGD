"""Fixed-generator comparisons with original BGD optimizer source."""
import copy
import pytest
import torch
from drift_aware_bgd.config import BGDConfig, DiffusionConfig
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.training import bgd_train_step
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter, original_bgd_class


def pair(k=3):
    torch.manual_seed(123)
    a = torch.nn.Linear(3, 2)
    b = copy.deepcopy(a)
    cfg = BGDConfig(std_init=0.06, mean_eta=1, mc_samples=k)
    return a, b, DiagonalBGD(a, cfg), OriginalBGDAdapter(b, cfg)


@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("batch_size", [1, 7])
def test_reference_and_independent_posterior_update(steps, batch_size):
    a, b, ind, original = pair()
    for t in range(steps):
        for k in range(3):
            ga = torch.Generator().manual_seed(9000 + 10*t + k)
            gb = torch.Generator().manual_seed(9000 + 10*t + k)
            ea = ind.sample_into_model(ga)
            eb = original.sample_into_model(gb)
            assert all(torch.equal(ea[n], eb[n]) for n in ea)
            for name, pa in a.named_parameters():
                grad = (pa.detach().sin() + 0.12 * (t+1)).clone()
                pa.grad = grad.clone()
                dict(b.named_parameters())[name].grad = grad.clone()
            ind.accumulate(ea, batch_size)
            original.accumulate(eb, batch_size)
        ind.step()
        original.step()
        for name in ind.mean:
            torch.testing.assert_close(original.mean[name], ind.mean[name], atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(original.std[name], ind.std[name], atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(original.last_g[name], ind.last_g[name], atol=2e-7, rtol=2e-6)


def test_original_class_is_loaded_from_pinned_source():
    assert original_bgd_class().__name__ == "BGD"
    assert original_bgd_class().__module__ == "_pinned_original_bgd_optimizer"


def test_paired_training_loop():
    a, b, ind, original = pair(k=2)
    x = torch.randn(9, 3, generator=torch.Generator().manual_seed(55))
    y = torch.randint(0, 2, (9,), generator=torch.Generator().manual_seed(56))
    ga = torch.Generator().manual_seed(9)
    gb = torch.Generator().manual_seed(9)
    for _ in range(3):
        bgd_train_step(a, ind, x, y, ga)
        bgd_train_step(b, original, x, y, gb)
    for name in ind.mean:
        torch.testing.assert_close(ind.mean[name], original.mean[name], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ind.std[name], original.std[name], atol=1e-6, rtol=1e-5)


def test_checkpoint_resume_reference_backend():
    _, b, _, original = pair(k=2)
    x = torch.randn(5, 3, generator=torch.Generator().manual_seed(10))
    y = torch.tensor([0, 1, 0, 1, 0])
    rng = torch.Generator().manual_seed(33)
    bgd_train_step(b, original, x, y, rng)
    state = copy.deepcopy(original.state_dict())
    network = copy.deepcopy(b.state_dict())
    rng_state = rng.get_state().clone()
    bgd_train_step(b, original, x, y, rng)
    expected = original.copy_posterior()
    resumed_model = torch.nn.Linear(3, 2)
    resumed_model.load_state_dict(network)
    resumed = OriginalBGDAdapter(resumed_model, original.cfg)
    resumed.load_state_dict(state)
    second_rng = torch.Generator().manual_seed(1)
    second_rng.set_state(rng_state)
    bgd_train_step(resumed_model, resumed, x, y, second_rng)
    for name in expected["mean"]:
        torch.testing.assert_close(resumed.mean[name], expected["mean"][name], atol=0, rtol=0)
        torch.testing.assert_close(resumed.std[name], expected["std"][name], atol=0, rtol=0)


def test_disabled_diffusion_is_exactly_inactive():
    _, _, _, original = pair(k=1)
    before = original.copy_posterior()
    original.apply_diffusion(DiffusionConfig(mode="none"), volatility=1.0)
    for name in before["mean"]:
        assert torch.equal(original.mean[name], before["mean"][name])
        assert torch.equal(original.std[name], before["std"][name])


def test_original_adapter_keeps_positive_scale_when_direct_float32_formula_cancels():
    model = torch.nn.Linear(1, 1, bias=False)
    opt = OriginalBGDAdapter(
        model, BGDConfig(std_init=0.06, mean_eta=1, mc_samples=1))
    name = next(iter(opt.std))
    # z=1e5 makes sqrt(1+z^2)-z round to zero in float32, while the exact
    # positive update remains representable.
    z = torch.tensor(1e5, dtype=opt.std[name].dtype)
    opt.acc_h[name].copy_(2 * z / opt.std[name])
    opt.mc_taken = 1
    opt.step()
    assert bool(torch.isfinite(opt.std[name]).all())
    assert bool((opt.std[name] > 0).all())
