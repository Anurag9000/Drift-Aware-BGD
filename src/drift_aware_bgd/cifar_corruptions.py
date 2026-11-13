"""Stateless reproducible CIFAR appearance domains; one shared label space."""
from __future__ import annotations

import torch
import torch.nn.functional as F


CORRUPTIONS = ("brightness", "contrast", "blur", "color_shift",
               "fixed_noise", "none")


def apply_cifar_domain(images: torch.Tensor, *, domain: int, cfg,
                       noise_template: torch.Tensor | None = None) -> torch.Tensor:
    """Convert uint8 NHWC to normalized float NCHW then apply one domain shift.

    Domain 0 always has no corruption. The fixed_noise condition is a
    deterministic sensor-pattern perturbation, not independent pixel noise
    sampled anew on every exposure.
    """
    if images.ndim != 4 or images.shape[1:] != (32,32,3):
        raise ValueError("CIFAR requires NHWC 32x32x3 image tensors")
    if not 0 <= domain < cfg.num_domains:
        raise ValueError("Unknown CIFAR source domain")
    x=images.permute(0,3,1,2).to(torch.float32)/255.
    severity={"mild":.3,"medium":.6,"strong":1.}[cfg.severity]
    level=float(domain/(cfg.num_domains-1)*cfg.cifar_severity_scale*severity)
    if level:
        if cfg.cifar_corruption=="brightness":
            x=x+level
        elif cfg.cifar_corruption=="contrast":
            center=x.mean(dim=(2,3),keepdim=True)
            x=center+(x-center)*(1+level)
        elif cfg.cifar_corruption=="blur":
            blurred=F.avg_pool2d(x,kernel_size=3,stride=1,padding=1)
            x=(1-min(level,1.))*x+min(level,1.)*blurred
        elif cfg.cifar_corruption=="color_shift":
            shift=x.new_tensor([level,0.,-level]).view(1,3,1,1)
            x=x+shift
        elif cfg.cifar_corruption=="fixed_noise":
            if noise_template is None or noise_template.shape!=(1,3,32,32):
                raise ValueError("Fixed sensor corruption requires a 1x3x32x32 template")
            x=x+level*noise_template.to(x)
        elif cfg.cifar_corruption!="none":
            raise ValueError("Unsupported CIFAR corruption type")
    return x.clamp(0,1).contiguous()
