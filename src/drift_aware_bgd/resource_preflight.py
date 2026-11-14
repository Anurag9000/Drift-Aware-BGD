"""Conservative static FP32 tensor-state estimates, not measured peak memory."""
from __future__ import annotations

from .config import RunConfig
from .foo_vb_feasibility import MAX_FACTOR_DIM, MAX_FACTOR_ELEMENTS


def model_parameter_count(cfg: RunConfig) -> int:
    m=cfg.model
    if m.backbone=="mlp":
        return ((m.input_dim+1)*m.hidden_dim +
                (m.hidden_dim+1)*m.hidden_dim +
                (m.hidden_dim+1)*m.num_classes)
    if m.backbone=="small_cnn":
        return (32*(3*3*3+1) + 64*(32*3*3+1) +
                m.hidden_dim*(64*8*8+1) +
                m.num_classes*(m.hidden_dim+1))
    raise ValueError("Unsupported model backbone")


def foo_vb_factor_elements(cfg: RunConfig) -> int:
    """Kronecker factor elements A(n+1,n+1) and B(m,m) per linear layer."""
    if cfg.model.backbone!="mlp":
        raise ValueError("Matrix FOO-VB factor estimate only supports an MLP")
    m=cfg.model
    shapes=((m.hidden_dim,m.input_dim+1),
            (m.hidden_dim,m.hidden_dim+1),
            (m.num_classes,m.hidden_dim+1))
    return sum(rows*rows+cols*cols for rows,cols in shapes)


def static_resource_estimate(cfg: RunConfig) -> dict:
    cfg.validate()
    parameters=model_parameter_count(cfg)
    # PyTorch default constructors use FP32. For custom precision, this is
    # only a declared assumption and not an observed memory measurement.
    base_bytes=parameters*4
    method=cfg.bgd.optimizer
    if method=="bgd":
        # Mean/std only. Extra BGD accumulators and temporary sampled
        # parameters are intentionally excluded from this lower bound.
        optimizer_bytes=parameters*2*4
        factors=0
    elif method=="foo_vb":
        factors=foo_vb_factor_elements(cfg)
        factor_dim=max(cfg.model.input_dim+1,cfg.model.hidden_dim+1,
                       cfg.model.num_classes)
        if factor_dim>MAX_FACTOR_DIM or factors>MAX_FACTOR_ELEMENTS:
            raise ValueError(
                "FOO-VB preflight rejects an impractically large covariance "
                f"factor: dimension={factor_dim}, elements={factors}")
        optimizer_bytes=(parameters+factors)*4
    elif method=="adam":
        factors=0
        optimizer_bytes=parameters*2*4
    else:
        factors=0
        optimizer_bytes=0
    return {
        "nominal_trainable_parameters":parameters,
        "fp32_model_parameter_bytes":base_bytes,
        "optimizer_state_lower_bound_bytes":optimizer_bytes,
        "static_parameter_and_optimizer_lower_bound_bytes":base_bytes+optimizer_bytes,
        "foo_vb_covariance_factor_elements":factors,
        "estimated_training_mc_forward_samples":
            cfg.stream.total_steps*cfg.bgd.mc_samples,
        "estimated_prequential_mc_forward_samples":
            cfg.stream.total_steps*cfg.bgd.prediction_samples,
        "meaning":"Conservative FP32 static state lower bound, not peak GPU memory",
    }
