"""Source-oriented matrix FOO-VB optimizer core (NOT yet a scientific baseline).

Implements the official matrix-normal M, A, B parameterization and E_a/E_b
Monte Carlo contractions with modern PyTorch numerical operations. This is
a standalone, checkpointable implementation; it is not registered in the
experiment CLI until source-level parity and compute controls are verified.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from .foo_vb_math import (
    matrix_normal_sample, matrix_normal_mean_update, solve_matrix_equation,
)
from .foo_vb_feasibility import require_foo_vb_feasible


@dataclass
class _FOOLayer:
    name: str
    module: nn.Linear
    mean: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    avg_g: torch.Tensor
    ea: torch.Tensor
    eb: torch.Tensor


class MatrixFOOVB:
    """A layerwise matrix-normal posterior with original fixed-point updates."""

    def __init__(self, model: nn.Module, *, mc_samples: int = 2,
                 alpha: float = 0.5, eta: float = 1.0):
        if not isinstance(mc_samples, int) or mc_samples < 1:
            raise ValueError("FOO-VB requires positive integer MC sample count")
        if not (0 < alpha < 1 and math.isfinite(float(eta)) and eta > 0):
            raise ValueError("Invalid FOO-VB alpha or eta")
        # Guard nonlinear trainable modules and pathological full-matrix
        # factor dimensions BEFORE allocating posterior factors.
        self.feasibility = require_foo_vb_feasible(model)
        self.model = model
        self.mc_samples = mc_samples
        self.alpha = alpha
        self.eta = eta
        self.mc_taken = 0
        self.layers = []
        seen = set()
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if mod.bias is None or not mod.weight.requires_grad or not mod.bias.requires_grad:
                raise ValueError("Source FOO-VB requires trainable Linear weights and biases")
            outputs, inputs = mod.weight.shape
            # Faithful to authors' init_param(use_custom_init=True).
            width = inputs+1
            mean_scale = math.sqrt(2*alpha/(inputs+2))
            scale = math.sqrt(math.sqrt(2*(1-alpha)/(inputs+2)))
            mean = mean_scale * torch.randn(
                (outputs, width), dtype=mod.weight.dtype, device=mod.weight.device)
            a = torch.eye(width, dtype=mean.dtype, device=mean.device)*scale
            b = torch.eye(outputs, dtype=mean.dtype, device=mean.device)*scale
            self.layers.append(_FOOLayer(
                name, mod, mean, a, b, torch.zeros_like(mean),
                torch.zeros_like(a), torch.zeros_like(b)))
            prefix = name+"." if name else ""
            seen.update((prefix+"weight", prefix+"bias"))
        if not self.layers:
            raise ValueError("FOO-VB needs at least one trainable Linear layer")
        active = {n for n,p in model.named_parameters() if p.requires_grad}
        if seen != active:
            raise ValueError("FOO-VB currently supports only Linear weight/bias pairs")
        self.last_g = {n: torch.zeros_like(p) for n,p in model.named_parameters()
                       if p.requires_grad}
        self.last_diffusion = 0.0
        self.set_to_mean()

    @torch.no_grad()
    def set_to_mean(self):
        for layer in self.layers:
            layer.module.weight.copy_(layer.mean[:, :-1])
            layer.module.bias.copy_(layer.mean[:, -1])

    @torch.no_grad()
    def sample_into_model(self, generator: torch.Generator):
        """Draw one MC perturbation per layer from the explicit training RNG."""
        phi = {}
        for layer in self.layers:
            eps = torch.randn(layer.mean.shape, dtype=layer.mean.dtype,
                              device=layer.mean.device, generator=generator)
            w = matrix_normal_sample(layer.mean, layer.a, layer.b, eps)
            layer.module.weight.copy_(w[:, :-1])
            layer.module.bias.copy_(w[:, -1])
            phi[layer.name] = eps
        return phi

    @torch.no_grad()
    def accumulate(self, eps: dict, batch_size: int,
                   *, gradients_are_means: bool = True):
        if batch_size < 1:
            raise ValueError("FOO-VB empty minibatch")
        if self.mc_taken >= self.mc_samples:
            raise RuntimeError("FOO-VB MC accumulators are already complete")
        if set(eps) != {layer.name for layer in self.layers}:
            raise ValueError("FOO-VB perturbation keys mismatch")
        scale = batch_size if gradients_are_means else 1
        # Never partially advance MC accumulators if a later layer is invalid.
        prepared = []
        for layer in self.layers:
            mod = layer.module
            if mod.weight.grad is None or mod.bias.grad is None:
                raise RuntimeError("FOO-VB missing complete linear-layer gradients")
            g = torch.cat((mod.weight.grad.detach(),
                           mod.bias.grad.detach().unsqueeze(1)), dim=1)*scale
            phi = eps[layer.name]
            if phi.shape != g.shape:
                raise ValueError("FOO-VB sampled noise shape mismatch")
            if not torch.isfinite(g).all() or not torch.isfinite(phi).all():
                raise FloatingPointError("Nonfinite FOO-VB MC gradient or noise")
            p, n = g.shape
            dg = g/self.mc_samples
            da = (g.T @ layer.b @ phi)/(self.mc_samples*p)
            db = (g @ layer.a @ phi.T)/(self.mc_samples*n)
            if not all(torch.isfinite(t).all() for t in (dg, da, db)):
                raise FloatingPointError("Nonfinite FOO-VB gradient contraction")
            prepared.append((layer, dg, da, db))
        for layer, dg, da, db in prepared:
            layer.avg_g.add_(dg)
            layer.ea.add_(da)
            layer.eb.add_(db)
        self.mc_taken += 1

    @torch.no_grad()
    def step(self):
        if self.mc_taken != self.mc_samples:
            raise RuntimeError("FOO-VB requires all MC gradients before step")
        # Nonlinear A/B solves may fail on singular or ill-conditioned data.
        # Prepare all layers before committing any posterior or gradient state.
        staged = []
        for layer in self.layers:
            new_mean = matrix_normal_mean_update(
                layer.mean, layer.a, layer.b, layer.avg_g, self.eta)
            new_a = solve_matrix_equation(
                layer.a@layer.a.T, layer.ea, preserve_input_dtype=True)
            new_b = solve_matrix_equation(
                layer.b@layer.b.T, layer.eb, preserve_input_dtype=True)
            if not all(torch.isfinite(t).all() for t in (new_mean,new_a,new_b)):
                raise FloatingPointError("Nonfinite FOO-VB posterior update")
            staged.append((layer,new_mean,new_a,new_b))
        for layer,new_mean,new_a,new_b in staged:
            prefix = layer.name+"." if layer.name else ""
            self.last_g[prefix+"weight"].copy_(layer.avg_g[:, :-1])
            self.last_g[prefix+"bias"].copy_(layer.avg_g[:, -1])
            layer.mean.copy_(new_mean)
            layer.a.copy_(new_a)
            layer.b.copy_(new_b)
            layer.avg_g.zero_()
            layer.ea.zero_()
            layer.eb.zero_()
        self.mc_taken = 0
        self.set_to_mean()
        self.assert_finite()

    @torch.no_grad()
    def assert_finite(self):
        for layer in self.layers:
            if not all(torch.isfinite(x).all()
                       for x in (layer.mean,layer.a,layer.b)):
                raise FloatingPointError("Nonfinite matrix FOO-VB posterior")

    def apply_diffusion(self, cfg, volatility: float, *, oracle_level=None):
        if cfg.mode != "none":
            raise ValueError("Original FOO-VB baseline cannot use BGD diffusion")
        return {"added_variance_mean":0.0, "cap_fraction":0.0}

    @torch.no_grad()
    def copy_posterior(self):
        return {layer.name: {"mean":layer.mean.clone(), "a":layer.a.clone(),
                             "b":layer.b.clone()} for layer in self.layers}

    @torch.no_grad()
    def kl_from(self, old, *, per_parameter=True):
        """KL(q_new || q_old) for each independent layerwise matrix-normal.

        This matches DiagonalBGD.kl_from's direction: compare the posterior
        BEFORE the most recent update with the posterior AFTER it. For a
        p-by-n weight matrix, Sigma=(A A^T) kron (B B^T), in column-major
        vectorization. Computing the KL through triangular/linear solves
        avoids materializing the impossible full (p*n)-squared covariance.

        This quantity is an exact Gaussian KL for the *approximating*
        matrix-normal families, not a claim of exact neural Bayesian evidence.
        """
        if set(old) != {layer.name for layer in self.layers}:
            raise ValueError("FOO-VB KL posterior layer identities mismatch")
        total = 0.0
        count = 0
        for layer in self.layers:
            state = old[layer.name]
            if not isinstance(state, dict) or set(state) != {"mean","a","b"}:
                raise ValueError("FOO-VB KL requires original mean/A/B factors")
            p, n = layer.mean.shape
            if (state["mean"].shape != (p,n) or
                    state["a"].shape != (n,n) or
                    state["b"].shape != (p,p)):
                raise ValueError("FOO-VB KL incompatible factor shapes")
            old_mu = state["mean"].to(
                device=layer.mean.device, dtype=torch.float64)
            old_a = state["a"].to(
                device=layer.mean.device, dtype=torch.float64)
            old_b = state["b"].to(
                device=layer.mean.device, dtype=torch.float64)
            new_mu = layer.mean.to(dtype=torch.float64)
            new_a = layer.a.to(dtype=torch.float64)
            new_b = layer.b.to(dtype=torch.float64)
            factors = (old_mu,old_a,old_b,new_mu,new_a,new_b)
            if not all(torch.isfinite(x).all() for x in factors):
                raise FloatingPointError("FOO-VB KL nonfinite posterior factors")
            # tr(Sigma_old^-1 Sigma_new) factorizes into two Frobenius norms.
            aa = torch.linalg.solve(old_a, new_a)
            bb = torch.linalg.solve(old_b, new_b)
            trace = aa.square().sum()*bb.square().sum()
            # || B_old^-1 (M_new-M_old) A_old^-T ||_F^2
            delta = new_mu-old_mu
            whitened = torch.linalg.solve(
                old_a, torch.linalg.solve(old_b, delta).T).T
            displacement = whitened.square().sum()
            # log |Sigma| = 2*p*log|A| + 2*n*log|B|.
            determinants = [
                torch.linalg.slogdet(x) for x in
                (new_a,old_a,new_b,old_b)
            ]
            if any(float(sign) == 0 for sign,_ in determinants):
                raise ValueError("FOO-VB KL singular matrix-normal factor")
            log_new_a, log_old_a = determinants[0][1], determinants[1][1]
            log_new_b, log_old_b = determinants[2][1], determinants[3][1]
            log_ratio = (
                2*p*(log_old_a-log_new_a) +
                2*n*(log_old_b-log_new_b))
            kl = 0.5*(trace+displacement-p*n+log_ratio)
            if not torch.isfinite(kl):
                raise FloatingPointError("Nonfinite matrix-normal KL")
            numerical_tolerance = 1e-7*max(p*n,1)
            if float(kl) < -numerical_tolerance:
                raise FloatingPointError("Negative matrix-normal KL")
            total += max(0.0, float(kl))
            count += p*n
        return total/count if per_parameter else total

    @torch.no_grad()
    def posterior_summary(self):
        widths, moments = [], []
        for layer in self.layers:
            diag_a=(layer.a@layer.a.T).diag().clamp_min(0)
            diag_b=(layer.b@layer.b.T).diag().clamp_min(0)
            std=torch.sqrt(torch.outer(diag_b,diag_a))
            moments.append(std.reshape(-1))
            widths.append([int(layer.mean.shape[0]),int(layer.mean.shape[1])])
        joined=torch.cat(moments)
        return {"kind":"foo_vb_matrix", "has_bayesian_posterior":True,
                "matrix_shapes":widths, "std_mean":float(joined.mean()),
                "std_min":float(joined.min()),"std_max":float(joined.max())}

    def state_dict(self):
        return {
            "mc_taken":self.mc_taken, "mc_samples":self.mc_samples,
            "alpha":self.alpha, "eta":self.eta,
            "layers":{l.name:{"mean":l.mean.clone(),"a":l.a.clone(),
                    "b":l.b.clone(),"avg_g":l.avg_g.clone(),
                    "ea":l.ea.clone(),"eb":l.eb.clone()}
                      for l in self.layers},
            "last_g":{n:g.clone() for n,g in self.last_g.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        if (state["mc_samples"] != self.mc_samples or
            state["alpha"] != self.alpha or state["eta"] != self.eta):
            raise ValueError("Incompatible FOO-VB checkpoint hyperparameters")
        if set(state["layers"]) != {l.name for l in self.layers}:
            raise ValueError("FOO-VB checkpoint layer mismatch")
        for layer in self.layers:
            for field in ("mean","a","b","avg_g","ea","eb"):
                tensor=getattr(layer,field)
                data=state["layers"][layer.name][field]
                if data.shape != tensor.shape:
                    raise ValueError("FOO-VB checkpoint tensor shape mismatch")
                tensor.copy_(data.to(device=tensor.device,dtype=tensor.dtype))
        if set(state["last_g"]) != set(self.last_g):
            raise ValueError("FOO-VB checkpoint gradient keys mismatch")
        for name,g in self.last_g.items():
            g.copy_(state["last_g"][name].to(device=g.device,dtype=g.dtype))
        self.mc_taken=int(state["mc_taken"])
        if not 0 <= self.mc_taken <= self.mc_samples:
            raise ValueError("FOO-VB checkpoint MC counter invalid")
        self.set_to_mean()
        self.assert_finite()
