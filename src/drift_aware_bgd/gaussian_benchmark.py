"""Gaussian joint-classification population and deterministic finite samples.

P(x,y|d) = Uniform(y) * N(x; separation*e_y + shift_d, std^2 I).
Analytic KL/TV are for the generating JOINT (x,y), not finite sample pools
or the image marginal P(x).
"""
from __future__ import annotations

import math
import torch


def class_means(dim: int, separation: float) -> torch.Tensor:
    if dim < 10 or not math.isfinite(separation) or separation <= 0:
        raise ValueError("Gaussian classes require dim>=10 and separation>0")
    means=torch.zeros((10,dim),dtype=torch.float32)
    means[torch.arange(10),torch.arange(10)]=separation
    return means


def domain_offset(cfg, domain: int):
    if not 0<=domain<cfg.num_domains:
        raise ValueError("Unknown generating domain")
    sev={"mild":.2,"medium":.5,"strong":1.}[cfg.severity]
    delta=torch.zeros(cfg.gaussian_dim,dtype=torch.float32)
    if cfg.track_b_gaussian_kind == "conditional_cycle":
        return delta
    coordinate = 10 if cfg.track_b_gaussian_kind == "nuisance_covariate" else 0
    delta[coordinate]=cfg.gaussian_shift_scale*sev*domain/(cfg.num_domains-1)
    return delta


def sample_base(cfg, n: int, seed: int):
    if n < 10:
        raise ValueError("At least 10 observations needed for balanced class sampling")
    rng=torch.Generator().manual_seed(int(seed))
    labels=torch.arange(n,dtype=torch.long)%10
    labels=labels[torch.randperm(n,generator=rng)]
    mean=class_means(cfg.gaussian_dim,cfg.gaussian_class_separation)
    x=mean[labels]+cfg.gaussian_std*torch.randn(
        (n,cfg.gaussian_dim),generator=rng)
    return x.contiguous(),labels.contiguous()


def load_gaussian(cfg):
    """Independent seeded train/validation/test base pools."""
    cfg.validate()
    return (
        sample_base(cfg,cfg.gaussian_train_size,cfg.training_seed+100003),
        sample_base(cfg,cfg.validation_size,cfg.training_seed+200003),
        sample_base(cfg,cfg.gaussian_test_size,cfg.training_seed+300003),
    )


def gaussian_joint_kl_tv(cfg, a: int, b: int) -> dict:
    """Exact population joint (X,Y) distance for equal isotropic covariance."""
    cfg.validate()
    delta=float(torch.linalg.vector_norm(
        domain_offset(cfg,a)-domain_offset(cfg,b)).item())
    # Cyclic permutation of uniform labels: identical input marginal,
    # but p(y|x) changes. Equal-covariance class means are equidistant.
    if cfg.track_b_gaussian_kind == "conditional_cycle":
        delta = (math.sqrt(2)*cfg.gaussian_class_separation
                 if (a-b) % 10 else 0.0)
    standardized=delta/cfg.gaussian_std
    return {"joint_kl":standardized**2/2,
            "joint_total_variation":math.erf(standardized/(2*math.sqrt(2))),
            "mean_shift_l2":delta,
            "distance_type":"population_joint_xy_equal_covariance"}
