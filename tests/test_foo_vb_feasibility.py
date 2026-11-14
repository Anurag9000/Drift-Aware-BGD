"""FOO-VB resource checks run BEFORE cubic-matrix factor allocations."""
import torch
import pytest

from drift_aware_bgd.foo_vb_feasibility import (
    assess_foo_vb_model,require_foo_vb_feasible,
)
from drift_aware_bgd.foo_vb_matrix import MatrixFOOVB


def test_tiny_mlp_factor_dimensions_and_cubic_proxy():
    model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.ReLU(),
                              torch.nn.Linear(4,2))
    report=assess_foo_vb_model(model)
    assert report.safe
    assert report.linear_layers==2
    assert report.factor_elements==(4**2+4**2)+(5**2+2**2)
    assert report.largest_factor_dimension==5
    assert report.cubic_solve_proxy==(4**3+4**3)+(5**3+2**3)
    assert require_foo_vb_feasible(model)==report


def test_unsupported_conv_weights_refused_before_posterior_allocation():
    model=torch.nn.Sequential(
        torch.nn.Conv2d(3,4,3),torch.nn.Flatten(),
        torch.nn.Linear(4,2))
    report=assess_foo_vb_model(model)
    assert not report.safe
    assert any("non-linear" in issue for issue in report.problems)
    with pytest.raises(ValueError,match="feasibility"):
        MatrixFOOVB(model,mc_samples=1)


def test_large_foo_factor_dimension_rejected_quickly():
    model=torch.nn.Linear(3072,200)
    report=assess_foo_vb_model(model)
    assert not report.safe
    assert report.largest_factor_dimension==3073
    with pytest.raises(ValueError,match="Factor dimension"):
        MatrixFOOVB(model,mc_samples=1)


def test_1024_input_original_mnist_footprint_remains_supported():
    model=torch.nn.Sequential(
        torch.nn.Linear(1024,200),torch.nn.ReLU(),
        torch.nn.Linear(200,200),torch.nn.ReLU(),
        torch.nn.Linear(200,10))
    report=assess_foo_vb_model(model)
    assert report.safe
    assert report.largest_factor_dimension==1025
    assert report.fp32_factor_bytes==report.factor_elements*4


def test_configurable_limit_rejection_and_bool_limit_rejection():
    model=torch.nn.Linear(3,4)
    assert not assess_foo_vb_model(model,max_factor_dim=3).safe
    with pytest.raises(ValueError):
        assess_foo_vb_model(model,max_factor_dim=True)
