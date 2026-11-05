from dataclasses import replace
import torch
from drift_aware_bgd.config import BGDConfig, DiffusionConfig
from drift_aware_bgd.optim import DiagonalBGD
from drift_aware_bgd.training import bgd_train_step


def test_closed_form_update_matches_original():
    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.2)
    opt = DiagonalBGD(model, BGDConfig(std_init=0.1, mean_eta=1, mc_samples=1))
    g = torch.Generator().manual_seed(9)
    eps = opt.sample_into_model(g)
    sampled = model.weight.detach().clone()
    # Our manual loss has a predefined SUM gradient for each sampled weight.
    with torch.no_grad():
        model.weight.grad = torch.tensor([[3.0, -2.0]])
    opt.accumulate(eps, batch_size=1, gradients_are_means=False)
    predicted_g = torch.tensor([[3.0, -2.0]])
    predicted_h = predicted_g * eps["weight"]
    sigma = torch.tensor(0.1)
    expected_mean = torch.full_like(sampled, 0.2) - sigma**2 * predicted_g
    z = sigma * predicted_h / 2
    expected_std = sigma * (torch.sqrt(1 + z.square()) - z)
    opt.step()
    assert torch.allclose(opt.mean["weight"], expected_mean, atol=1e-7)
    assert torch.allclose(opt.std["weight"], expected_std, atol=1e-7)
    assert torch.allclose(model.weight, expected_mean, atol=1e-7)


def test_no_diffusion_reduces_to_bgd():
    torch.manual_seed(7)
    first = torch.nn.Linear(3, 2)
    second = torch.nn.Linear(3, 2)
    second.load_state_dict(first.state_dict())
    cfg = BGDConfig(std_init=0.05, mc_samples=2)
    a, b = DiagonalBGD(first, cfg), DiagonalBGD(second, cfg)
    rng_a = torch.Generator().manual_seed(2)
    rng_b = torch.Generator().manual_seed(2)
    inputs = torch.randn(5, 3)
    labels = torch.tensor([0, 1, 1, 0, 1])
    for _ in range(3):
        b.apply_diffusion(DiffusionConfig(mode="selective", strength=0),
                          volatility=1.0)
        bgd_train_step(first, a, inputs, labels, rng_a)
        bgd_train_step(second, b, inputs, labels, rng_b)
        for name in a.mean:
            assert torch.equal(a.mean[name], b.mean[name])
            assert torch.equal(a.std[name], b.std[name])


def test_diffusion_is_bounded_and_selective():
    model = torch.nn.Linear(2, 1, bias=False)
    opt = DiagonalBGD(model, BGDConfig(std_init=0.1, mc_samples=1))
    with torch.no_grad():
        opt.std["weight"][0, 0] = 0.001
    config = DiffusionConfig(mode="selective", strength=1, min_gate=0.01,
                             max_std_multiplier=1.5)
    before = opt.std["weight"].square().clone()
    opt.apply_diffusion(config, 1.0)
    after = opt.std["weight"].square()
    assert after[0, 0] - before[0, 0] < after[0, 1] - before[0, 1]
    for _ in range(30):
        opt.apply_diffusion(config, 1.0)
    assert (opt.std["weight"] <= 0.15 + 1e-6).all()


def test_gradient_aggregation_uses_sum_not_mean():
    model = torch.nn.Linear(1, 1, bias=False)
    opt = DiagonalBGD(model, BGDConfig(mc_samples=1))
    eps = {"weight": torch.ones_like(model.weight)}
    model.weight.grad = torch.full_like(model.weight, 0.5)
    opt.accumulate(eps, 8, gradients_are_means=True)
    assert opt.acc_g["weight"].item() == 4.0
