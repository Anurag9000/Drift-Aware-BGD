"""Shared-stream point-estimate SGD and Adam controls.

This facade deliberately implements the same trainer interface as DiagonalBGD,
but has no Bayesian posterior. It never receives source domain identities.
"""
from __future__ import annotations
import torch
from torch import nn
from .config import BGDConfig, DiffusionConfig


class PointOptimizer:
    def __init__(self, model: nn.Module, cfg: BGDConfig):
        if cfg.optimizer not in {"sgd","adam"} or cfg.mc_samples != 1:
            raise ValueError("Point optimizer requires SGD/Adam and K=1")
        self.model = model
        self.cfg = cfg
        self.optimizer = (torch.optim.SGD(model.parameters(), lr=cfg.point_lr)
                          if cfg.optimizer == "sgd" else
                          torch.optim.Adam(model.parameters(), lr=cfg.point_lr))
        self.last_g = {n: torch.zeros_like(p) for n,p in model.named_parameters()
                       if p.requires_grad}
        self.last_diffusion = 0.0

    def sample_into_model(self, generator: torch.Generator) -> dict:
        return {}

    def set_to_mean(self) -> None:
        return None

    def accumulate(self, eps: dict, batch_size: int,
                   *, gradients_are_means: bool = True) -> None:
        if batch_size < 1:
            raise ValueError("Zero examples")

    def step(self) -> None:
        with torch.no_grad():
            for n,p in self.model.named_parameters():
                if p.grad is not None:
                    self.last_g[n].copy_(p.grad)
        self.optimizer.step()

    def apply_diffusion(self, cfg: DiffusionConfig, volatility: float,
                        *, oracle_level=None) -> dict:
        if cfg.mode != "none":
            raise ValueError("Point estimators cannot diffuse BGD uncertainty")
        return {"added_variance_mean": 0.0, "cap_fraction": 0.0}

    def copy_posterior(self) -> dict:
        return {}

    def kl_from(self, old: dict, *, per_parameter: bool = True):
        return None

    def posterior_summary(self) -> dict:
        return {"kind": self.cfg.optimizer, "has_bayesian_posterior": False}

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(),
                "last_g": {n: v.clone() for n, v in self.last_g.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        for n, v in self.last_g.items():
            if n not in state["last_g"]:
                raise ValueError("Missing gradient-history parameter")
            v.copy_(state["last_g"][n].to(v.device))
