"""Causal surprise + lagged posterior KL + lagged gradient conflict CUSUM.

A frozen calibration must be provided to enable detection. With enabled=False,
the same diagnostic mechanisms operate but no alarm/adaptation is emitted.
"""
from __future__ import annotations
import copy
import math
import torch
from .config import DetectorConfig
from .detector import Detection


class ThreeSignalCUSUM:
    def __init__(self, cfg: DetectorConfig):
        cfg.validate()
        if cfg.mode != "proposal_cusum":
            raise ValueError("Requires proposal_cusum detector mode")
        self.cfg = cfg
        self.steps = 0
        self.cusum = 0.0
        self.volatility = 0.0
        self.active = False
        self.active_duration = 0
        self.rate_proxy = 0.0
        self.acceleration_proxy = 0.0
        self.fast = 0.0
        self.persistent = 0.0
        self.last_kl = None
        self.last_conflict = None
        self.fast_grad = None
        self.slow_grad = None
        self.last_surprise_z = 0.0
        self.last_kl_z = 0.0
        self.last_conflict_z = 0.0

    def _normalize(self, name: str, value: float | None) -> float:
        if value is None:
            return 0.0
        ref = self.cfg.calibration[name]
        scale = max(1.4826 * ref["mad"], ref["scale_floor"])
        z = (value - ref["median"]) / scale
        return max(-self.cfg.z_clip, min(self.cfg.z_clip, z))

    def observe(self, surprise: float) -> Detection:
        if not math.isfinite(float(surprise)):
            raise FloatingPointError("Nonfinite prequential surprise")
        self.steps += 1
        # During startup, the network's initial fitting transient should
        # not trigger environmental drift adaptation. Do not build CUSUM
        # memory in this period; KL/gradient diagnostics still update after
        # each optimization step and become available causally afterwards.
        if not self.cfg.enabled or self.steps <= self.cfg.warmup_steps:
            return Detection(0.0, False, False, 0.0, 0.0, 0.0,
                             self.last_conflict)
        zs = self._normalize("surprise", surprise)
        zd = self._normalize("kl", self.last_kl)
        zc = self._normalize("conflict", self.last_conflict)
        self.last_surprise_z = zs
        self.last_kl_z = zd
        self.last_conflict_z = zc
        ws, wd, wc = self.cfg.cusum_weights
        evidence = ws*zs + wd*zd + wc*zc
        if self.cfg.cusum_instantaneous:
            # Single-batch response: no evidence accumulation. Recalibrate
            # independently because the stationary alarm distribution changes.
            accumulated = evidence - self.cfg.cusum_kappa
        else:
            accumulated = self.cfg.cusum_leak * self.cusum + evidence - self.cfg.cusum_kappa
        limit = self.cfg.cusum_high if self.cfg.cusum_anti_windup else self.cfg.cusum_max
        self.cusum = min(limit, max(0.0, accumulated))
        previous = self.volatility
        self.volatility = min(1.0, max(0.0,
            (self.cusum - self.cfg.cusum_low) /
            (self.cfg.cusum_high - self.cfg.cusum_low)))
        active_now = self.volatility >= 0.5
        alarm = active_now and not self.active
        self.active = active_now
        self.active_duration = self.active_duration+1 if self.active else 0
        rate = max(0.0, self.volatility-previous)
        self.acceleration_proxy = rate-self.rate_proxy
        self.rate_proxy = rate
        self.fast = evidence
        self.persistent = self.cusum
        return Detection(self.volatility, alarm, self.active, zs,
                         self.fast, self.persistent, self.last_conflict,
                         self.rate_proxy, self.acceleration_proxy,
                         self.active_duration)

    @torch.no_grad()
    def update_posterior_kl(self, value: float) -> None:
        if not math.isfinite(float(value)) or value < -1e-7:
            raise FloatingPointError("Invalid lagged posterior KL")
        self.last_kl = max(0.0, float(value))

    @torch.no_grad()
    def update_gradient(self, grads: dict[str, torch.Tensor]) -> float | None:
        if self.fast_grad is None:
            self.fast_grad = {n: g.detach().clone() for n, g in grads.items()}
            self.slow_grad = {n: g.detach().clone() for n, g in grads.items()}
            self.last_conflict = None
            return None
        dot, ns, nl = 0.0, 0.0, 0.0
        for name, g0 in grads.items():
            g = g0.detach()
            short, long = self.fast_grad[name], self.slow_grad[name]
            short.mul_(self.cfg.cusum_fast_decay).add_(g, alpha=1-self.cfg.cusum_fast_decay)
            long.mul_(self.cfg.cusum_slow_decay).add_(g, alpha=1-self.cfg.cusum_slow_decay)
            dot += float((short*long).sum())
            ns += float((short*short).sum())
            nl += float((long*long).sum())
        if ns <= 1e-20 or nl <= 1e-20:
            self.last_conflict = None
        else:
            self.last_conflict = min(2.0, max(0.0,
                1.0 - dot / (math.sqrt(ns*nl)+1e-12)))
        return self.last_conflict

    def state_dict(self) -> dict:
        return {key: copy.deepcopy(getattr(self, key)) for key in (
            "steps", "cusum", "volatility", "active", "active_duration",
            "rate_proxy", "acceleration_proxy", "fast", "persistent",
            "last_kl", "last_conflict", "fast_grad", "slow_grad",
            "last_surprise_z", "last_kl_z", "last_conflict_z")}

    def load_state_dict(self, state: dict) -> None:
        for key in self.state_dict():
            if key not in state:
                raise ValueError(f"Missing CUSUM checkpoint key {key}")
            setattr(self, key, state[key])
