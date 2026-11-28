"""Original diagonal-Gaussian BGD and optional predictive-prior process noise.

Gradient loss is SUM over examples, following the original BGD code's
mean-loss gradient * batch-size accumulation convention.
"""
from __future__ import annotations

import math
from typing import Iterable
import torch
from torch import nn
from .config import BGDConfig, DiffusionConfig


class DiagonalBGD:
    def __init__(self, model: nn.Module, cfg: BGDConfig):
        cfg.validate()
        self.model = model
        self.cfg = cfg
        self.parameters = [(name, p) for name, p in model.named_parameters()
                           if p.requires_grad]
        if not self.parameters:
            raise ValueError("BGD requires trainable parameters")
        self.mean = {n: p.detach().clone() for n, p in self.parameters}
        self.std = {n: torch.full_like(p, cfg.std_init) for n, p in self.parameters}
        self.initial_variance = {n: torch.full_like(p, cfg.std_init ** 2)
                                 for n, p in self.parameters}
        self.acc_g = {n: torch.zeros_like(p) for n, p in self.parameters}
        self.acc_h = {n: torch.zeros_like(p) for n, p in self.parameters}
        self.last_g = {n: torch.zeros_like(p) for n, p in self.parameters}
        self.mc_taken = 0
        self.last_diffusion = 0.0
        self.cumulative_diffusion = 0.0

    @torch.no_grad()
    def set_to_mean(self) -> None:
        for n, p in self.parameters:
            p.copy_(self.mean[n])

    @torch.no_grad()
    def sample_into_model(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        eps = {}
        for n, p in self.parameters:
            e = torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=generator)
            p.copy_(self.mean[n] + self.std[n] * e)
            eps[n] = e
        return eps

    @torch.no_grad()
    def accumulate(self, eps: dict[str, torch.Tensor], batch_size: int,
                   *, gradients_are_means: bool = True) -> None:
        if batch_size < 1:
            raise ValueError("Cannot aggregate zero-sized batch")
        scale = batch_size if gradients_are_means else 1
        for n, p in self.parameters:
            if p.grad is None:
                continue
            g = p.grad.detach() * scale
            self.acc_g[n].add_(g)
            self.acc_h[n].add_(g * eps[n])
        self.mc_taken += 1

    @torch.no_grad()
    def apply_diffusion(self, cfg: DiffusionConfig, volatility: float,
                        *, oracle_level: float | None = None) -> dict:
        cfg.validate()
        if cfg.mode in {"proposal_selective", "proposal_global", "proposal_constant",
                        "proposal_gate_power", "proposal_gate_inverse",
                        "proposal_gate_threshold", "proposal_gate_tensorwise"}:
            from .prior_dynamics import apply_proposal_diffusion
            return apply_proposal_diffusion(self, cfg, volatility)
        if cfg.mode == "none" or cfg.strength == 0:
            self.last_diffusion = 0.0
            return {"added_variance_mean": 0.0, "cap_fraction": 0.0}
        if cfg.mode == "constant":
            level = cfg.constant_level
        elif cfg.mode == "oracle":
            if oracle_level is None:
                raise ValueError("Oracle method requires environment-only oracle level")
            level = oracle_level
        else:
            level = volatility
        if not math.isfinite(float(level)):
            raise ValueError("Non-finite volatility")
        level = min(1.0, max(0.0, float(level)))
        total, capped, added = 0, 0, 0.0
        for n, _ in self.parameters:
            v = self.std[n].square()
            base = self.initial_variance[n]
            if cfg.mode in {"selective", "rate_selective"}:
                ratio = torch.clamp(v / base.clamp_min(1e-30), 0.0, 1.0)
                gate = cfg.min_gate + (1 - cfg.min_gate) * ratio.pow(cfg.exponent)
            else:
                gate = torch.ones_like(v)
            proposed = v + cfg.strength * level * base * gate
            maximum = base * cfg.max_std_multiplier ** 2
            # Only cap added diffusion; do not silently reduce pre-existing BGD variance.
            bounded = torch.maximum(v, torch.minimum(proposed, maximum))
            increment = (bounded - v).clamp_min(0)
            self.std[n].copy_(bounded.clamp_min(self.cfg.min_std ** 2).sqrt())
            added += float(increment.sum().item())
            capped += int((bounded >= maximum).sum().item())
            total += v.numel()
        self.last_diffusion = added / max(1, total)
        self.cumulative_diffusion += added
        return {"added_variance_mean": self.last_diffusion,
                "cap_fraction": capped / max(1, total)}

    @torch.no_grad()
    def step(self) -> None:
        if self.mc_taken != self.cfg.mc_samples:
            raise RuntimeError(f"Expected {self.cfg.mc_samples} MC gradients, got {self.mc_taken}")
        for n, _ in self.parameters:
            g = self.acc_g[n] / self.mc_taken
            h = self.acc_h[n] / self.mc_taken
            sigma = self.std[n]
            self.mean[n].add_(-self.cfg.mean_eta * sigma.square() * g)
            z = sigma * h / 2
            # exp(-asinh(z)) == sqrt(1+z^2)-z; numerically stable.
            sigma_new = sigma * torch.exp(-torch.asinh(z))
            self.std[n].copy_(sigma_new.clamp_min(self.cfg.min_std))
            self.last_g[n].copy_(g)
            self.acc_g[n].zero_()
            self.acc_h[n].zero_()
        self.mc_taken = 0
        self.set_to_mean()
        self.assert_finite()

    @torch.no_grad()
    def assert_finite(self) -> None:
        for n, _ in self.parameters:
            if not (torch.isfinite(self.mean[n]).all()
                    and torch.isfinite(self.std[n]).all()
                    and (self.std[n] > 0).all()):
                raise FloatingPointError(f"Invalid BGD posterior for parameter {n}")

    @torch.no_grad()
    def posterior_summary(self) -> dict:
        means = torch.cat([v.detach().flatten() for v in self.std.values()])
        q = torch.quantile(means, torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99],
                                              device=means.device))
        variance=means.square()
        initial=torch.cat([v.detach().flatten()
                           for v in self.initial_variance.values()])
        ratio=variance/initial.clamp_min(1e-30)
        eta_sigma2=self.cfg.mean_eta*variance
        entropy=(.5*torch.log(2*math.pi*math.e*
                             variance.clamp_min(1e-30))).mean()
        last_gradient=torch.cat([g.detach().flatten()
                                 for g in self.last_g.values()])
        layers = {}
        for name, tensor in self.std.items():
            layer_var=tensor.square()
            layer_ratio=layer_var/self.initial_variance[name].clamp_min(1e-30)
            layers[name] = {
                "mean":float(tensor.mean()),
                "min":float(tensor.min()),
                "max":float(tensor.max()),
                "plasticity_ratio_mean":float(layer_ratio.mean()),
                "effective_mean_update_coeff_mean":
                    float((self.cfg.mean_eta*layer_var).mean()),
            }
        return {"std_mean": float(means.mean()),
                "std_min": float(means.min()),
                "std_median": float(q[2]),
                "std_max": float(means.max()),
                "std_q01": float(q[0]), "std_q10": float(q[1]),
                "std_q90": float(q[3]), "std_q99": float(q[4]),
                "mean_posterior_variance":float(variance.mean()),
                "plasticity_ratio_mean":float(ratio.mean()),
                "plasticity_ratio_median":float(ratio.median()),
                "plasticity_ratio_p01":float(torch.quantile(ratio, .01)),
                "plasticity_ratio_p10":float(torch.quantile(ratio, .10)),
                "plasticity_ratio_p90":float(torch.quantile(ratio, .90)),
                "plasticity_ratio_p99":float(torch.quantile(ratio, .99)),
                "plasticity_fraction_below_50pct":float((ratio < .5).float().mean()),
                "plasticity_fraction_below_90pct":float((ratio < .9).float().mean()),
                "plasticity_fraction_below_10pct":
                    float((ratio<.1).float().mean()),
                "effective_mean_update_coeff_mean":float(eta_sigma2.mean()),
                "effective_mean_update_coeff_max":float(eta_sigma2.max()),
                "posterior_entropy_nats_per_parameter":float(entropy),
                "last_gradient_rms":
                    float(last_gradient.square().mean().sqrt()),
                "layer_std": layers,
                "last_diffusion_mean": self.last_diffusion,
                "cumulative_diffusion": self.cumulative_diffusion}

    @torch.no_grad()
    def copy_posterior(self) -> dict:
        return {"mean": {n: v.clone() for n, v in self.mean.items()},
                "std": {n: v.clone() for n, v in self.std.items()}}

    @torch.no_grad()
    def kl_from(self, old: dict, *, per_parameter: bool = True) -> float:
        total, nparams = 0.0, 0
        for n in self.mean:
            # Evaluate in float64: float32 squaring, variance ratios, or
            # squared mean displacement can overflow even when every
            # posterior tensor is finite and the resulting KL is representable.
            old_std = old["std"][n].to(torch.float64)
            new_std = self.std[n].to(torch.float64)
            old_mean = old["mean"][n].to(torch.float64)
            new_mean = self.mean[n].to(torch.float64)
            v0 = old_std.square().clamp_min(1e-24)
            v1 = new_std.square().clamp_min(1e-24)
            # PDF Eq. (12): KL(q_current || q_previous), not the reverse.
            kl = 0.5 * (torch.log(v0) - torch.log(v1) +
                        (v1 + (old_mean - new_mean).square()) / v0 - 1.0)
            total += float(kl.sum().item())
            nparams += kl.numel()
        return total / nparams if per_parameter else total

    def state_dict(self) -> dict:
        """Return a snapshot, not aliases into live trainable posterior tensors."""
        fields=("mean","std","initial_variance","acc_g","acc_h","last_g")
        return {
            **{field:{n:v.detach().clone()
                      for n,v in getattr(self,field).items()}
               for field in fields},
            "mc_taken":self.mc_taken,
            "last_diffusion":self.last_diffusion,
            "cumulative_diffusion":self.cumulative_diffusion,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        """Validate every tensor and scalar before changing ANY optimizer state.

        A failed load must leave the previous posterior intact, including
        its stochastic-gradient accumulators and the model's parameters.
        This is especially important for partial/replayed scientific jobs.
        """
        fields=("mean","std","initial_variance","acc_g","acc_h","last_g")
        scalars=("mc_taken","last_diffusion","cumulative_diffusion")
        if not isinstance(state,dict) or set(state)!=set(fields+scalars):
            raise ValueError("BGD checkpoint has missing or unexpected fields")
        candidate={}
        for field in fields:
            reference=getattr(self,field)
            recorded=state[field]
            if not isinstance(recorded,dict) or set(recorded)!=set(reference):
                raise ValueError(f"BGD state parameter mismatch: {field}")
            candidate[field]={}
            for name,stored in recorded.items():
                target=reference[name]
                if not isinstance(stored,torch.Tensor):
                    raise ValueError(f"BGD checkpoint requires a tensor: {field}/{name}")
                if stored.shape!=target.shape or stored.dtype!=target.dtype:
                    raise ValueError(f"BGD shape/dtype mismatch: {field}/{name}")
                if not bool(torch.isfinite(stored).all()):
                    raise ValueError(f"BGD nonfinite checkpoint tensor: {field}/{name}")
                if field in {"std","initial_variance"} and not bool((stored>0).all()):
                    raise ValueError(f"BGD nonpositive posterior scale: {field}/{name}")
                candidate[field][name]=stored.detach().to(
                    device=target.device).clone()
        mc=state["mc_taken"]
        if (type(mc) is not int or mc<0 or mc>self.cfg.mc_samples):
            raise ValueError("BGD checkpoint has invalid Monte Carlo sample count")
        numerical=[]
        for field in scalars[1:]:
            value=state[field]
            if (isinstance(value,bool) or
                    not isinstance(value,(int,float)) or
                    not math.isfinite(value) or value<0):
                raise ValueError(f"BGD checkpoint has invalid {field}")
            numerical.append(float(value))
        for field in fields:
            target=getattr(self,field)
            for name,value in candidate[field].items():
                target[name].copy_(value)
        self.mc_taken=mc
        self.last_diffusion,self.cumulative_diffusion=numerical
        self.set_to_mean()
