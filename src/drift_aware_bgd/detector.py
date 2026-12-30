"""Task-free causal predictive-surprise detector and gradient-change diagnostics."""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import math
import torch
from .config import DetectorConfig


@dataclass
class Detection:
    volatility: float
    alarm: bool
    active: bool
    surprise_z: float
    fast: float
    persistent: float
    gradient_conflict: float | None
    rate_proxy: float = 0.0
    acceleration_proxy: float = 0.0
    active_duration: int = 0


class VolatilityDetector:
    """No task ID, change-point labels, future values or hidden stream metadata."""

    def __init__(self, cfg: DetectorConfig):
        cfg.validate()
        self.cfg = cfg
        self.steps = 0
        self.reference_mean = 0.0
        self.reference_m2 = 0.0
        self.reference_count = 0
        self.fast = 0.0
        self.persistent = 0.0
        self.volatility = 0.0
        self.active = False
        self.high_streak = 0
        self.low_streak = 0
        self.last_alarm_step = -10**10
        self.last_conflict = None
        self.history_grad = None
        self.rate_proxy = 0.0
        self.acceleration_proxy = 0.0
        self.active_duration = 0

    def _reference_std(self) -> float:
        if self.reference_count < 2:
            return 1.0
        return math.sqrt(max(1e-8, self.reference_m2 / (self.reference_count - 1)))

    def _update_reference(self, surprise: float, rate: float) -> None:
        if self.reference_count < self.cfg.warmup_steps:
            self.reference_count += 1
            delta = surprise - self.reference_mean
            self.reference_mean += delta / self.reference_count
            self.reference_m2 += delta * (surprise - self.reference_mean)
        elif rate > 0:
            old_mean = self.reference_mean
            self.reference_mean += rate * (surprise - old_mean)
            old_var = self._reference_std() ** 2
            new_var = (1-rate) * (old_var + rate * (surprise-old_mean)**2)
            self.reference_m2 = max(new_var, 1e-8) * (self.reference_count - 1)

    @staticmethod
    def _activate(x: float, low: float, high: float) -> float:
        return min(1.0, max(0.0, (x - low) / (high - low)))

    def observe(self, surprise: float) -> Detection:
        """Consume pre-update surprise once labels become available, before learning."""
        if not math.isfinite(surprise):
            raise FloatingPointError("Non-finite predictive surprise")
        self.steps += 1
        if not self.cfg.enabled or self.steps <= self.cfg.warmup_steps:
            self._update_reference(surprise, 0)
            return Detection(0.0, False, False, 0.0, 0.0, 0.0, self.last_conflict)

        z = (surprise-self.reference_mean) / self._reference_std()
        z = max(-self.cfg.z_clip, min(self.cfg.z_clip, z))
        excess = max(0.0, z-self.cfg.excess_threshold)
        if self.cfg.use_gradient_conflict and self.last_conflict is not None:
            excess += self.cfg.gradient_weight * self.last_conflict
        self.fast = self.cfg.fast_decay*self.fast+(1-self.cfg.fast_decay)*excess
        self.persistent = (self.cfg.persistent_decay*self.persistent+
                           (1-self.cfg.persistent_decay)*excess)
        vol = self._activate(self.fast, self.cfg.fast_low, self.cfg.fast_high)
        vol *= self._activate(self.persistent, self.cfg.persistent_low,
                              self.cfg.persistent_high)
        self.volatility = vol
        next_rate = max(0.0, self.fast - self.persistent)
        self.acceleration_proxy = next_rate - self.rate_proxy
        self.rate_proxy = next_rate
        alarm = False
        if not self.active:
            self.high_streak = self.high_streak + 1 if vol >= self.cfg.alarm_high else 0
            if (self.high_streak >= self.cfg.alarm_consecutive and
                    self.steps - self.last_alarm_step > self.cfg.cooldown_steps):
                alarm, self.active = True, True
                self.last_alarm_step = self.steps
                self.high_streak = 0
        else:
            self.low_streak = self.low_streak + 1 if vol <= self.cfg.alarm_low else 0
            if self.low_streak >= self.cfg.quiet_consecutive:
                self.active = False
                self.low_streak = 0
        self.active_duration = self.active_duration + 1 if self.active else 0
        if not self.active and vol <= self.cfg.alarm_low:
            self._update_reference(surprise, self.cfg.reference_rate)
        return Detection(vol, alarm, self.active, z,
                         self.fast, self.persistent, self.last_conflict,
                         self.rate_proxy, self.acceleration_proxy, self.active_duration)

    @torch.no_grad()
    def update_gradient(self, grads: dict[str, torch.Tensor]) -> float | None:
        """Current gradient is used only as evidence for subsequent updates."""
        if self.history_grad is None:
            self.history_grad = {n: g.detach().clone()
                                 for n, g in grads.items()}
            self.last_conflict = None
            return None
        numerator = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for n, grad in grads.items():
            prev = self.history_grad[n]
            g = grad.detach()
            numerator += float((g*prev).sum().item())
            norm_a += float((g*g).sum().item())
            norm_b += float((prev*prev).sum().item())
            prev.mul_(self.cfg.gradient_decay).add_(g, alpha=1-self.cfg.gradient_decay)
        self.last_conflict = (max(0.0, min(1.0, 0.5*(1-numerator /
            (math.sqrt(norm_a*norm_b)+1e-12)))) if norm_a > 1e-20 and norm_b > 1e-20
            else None)
        return self.last_conflict

    def state_dict(self) -> dict:
        return {k: copy.deepcopy(getattr(self, k)) for k in (
            "steps", "reference_mean", "reference_m2", "reference_count",
            "fast", "persistent", "volatility", "active", "high_streak",
            "low_streak", "last_alarm_step", "last_conflict", "history_grad",
            "rate_proxy", "acceleration_proxy", "active_duration")}

    def load_state_dict(self, state: dict) -> None:
        for key in self.state_dict():
            if key not in state:
                raise ValueError(f"Missing detector state: {key}")
            setattr(self, key, state[key])
