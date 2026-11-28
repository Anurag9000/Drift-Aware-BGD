"""Independent Gaussian check of proposal Eq. (12) KL direction."""
import math
import pytest
import torch
from drift_aware_bgd.config import BGDConfig
from drift_aware_bgd.optim import DiagonalBGD

def test_new_to_old_not_old_to_new():
    opt = DiagonalBGD(torch.nn.Linear(1, 1, bias=False), BGDConfig())
    previous = opt.copy_posterior()
    for name in opt.std:
        opt.std[name].mul_(2.0)
    new_to_old = 0.5 * (math.log(1/4) + 4 - 1)
    old_to_new = 0.5 * (math.log(4) + 1/4 - 1)
    assert opt.kl_from(previous) == pytest.approx(new_to_old, abs=1e-6)
    assert opt.kl_from(previous) != pytest.approx(old_to_new, abs=1e-2)

def test_same_distribution_is_zero():
    opt = DiagonalBGD(torch.nn.Linear(2, 1, bias=False), BGDConfig())
    assert opt.kl_from(opt.copy_posterior()) == pytest.approx(0, abs=1e-7)

def test_finite_large_mean_displacement_does_not_overflow_float32_kl():
    opt = DiagonalBGD(torch.nn.Linear(1, 1, bias=False), BGDConfig())
    previous = opt.copy_posterior()
    for value in opt.mean.values():
        value.fill_(1e20)
    kl = opt.kl_from(previous)
    assert math.isfinite(kl)
    assert kl > 1e40
