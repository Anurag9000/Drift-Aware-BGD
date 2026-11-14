from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.resource_preflight import (
    model_parameter_count,foo_vb_factor_elements,static_resource_estimate,
)


def test_mlp_model_and_diagonal_bgd_state_lower_bound():
    cfg=RunConfig()
    estimate=static_resource_estimate(cfg)
    assert model_parameter_count(cfg)==247210
    assert estimate["fp32_model_parameter_bytes"]==247210*4
    assert estimate["static_parameter_and_optimizer_lower_bound_bytes"]==247210*12
    assert estimate["foo_vb_covariance_factor_elements"]==0


def test_foo_vb_kronecker_factors_include_large_input_covariance():
    cfg=RunConfig()
    cfg=replace(cfg,bgd=replace(cfg.bgd,optimizer="foo_vb"))
    factors=foo_vb_factor_elements(cfg)
    assert factors >= (cfg.model.input_dim+1)**2
    estimate=static_resource_estimate(cfg)
    assert estimate["foo_vb_covariance_factor_elements"]==factors
    assert estimate["optimizer_state_lower_bound_bytes"] == 4*(247210+factors)


def test_cifar_cnn_count_and_foo_vb_rejection():
    cfg=RunConfig()
    cfg=replace(cfg,model=replace(cfg.model,input_dim=3072,backbone="small_cnn"),
                stream=replace(cfg.stream,name="cifar10"))
    assert model_parameter_count(cfg)>800000
    assert static_resource_estimate(cfg)["foo_vb_covariance_factor_elements"]==0
    with pytest.raises(ValueError):
        replace(cfg,bgd=replace(cfg.bgd,optimizer="foo_vb")).validate()


def test_hardware_free_preflight_rejects_oversized_cifar_foo_vb_mlp():
    # CIFAR's vector MLP is otherwise a valid ten-class tensor shape,
    # but its first matrix-normal input factor would be 3073x3073.
    base=RunConfig()
    cfg=replace(base,
        model=replace(base.model,input_dim=3072,backbone="mlp"),
        stream=replace(base.stream,name="cifar10"),
        bgd=replace(base.bgd,optimizer="foo_vb"))
    cfg.validate()
    with pytest.raises(ValueError,match="FOO-VB preflight"):
        static_resource_estimate(cfg)
