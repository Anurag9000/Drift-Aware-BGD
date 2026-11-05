"""Strict exposure-balanced finite streaming schedules for controlled distribution drift."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .config import StreamConfig


@dataclass(frozen=True)
class StepPlan:
    phase: str
    from_domain: int
    to_domain: int
    from_count: int
    to_count: int
    weight: float
    transition_index: int | None

    @property
    def batch_size(self) -> int:
        return self.from_count + self.to_count


class BalancedSchedule:
    """Every domain receives exactly T*B/J scheduled presentations.

    Equal exposure is possible using full pure-task minibatches because the
    supported symmetric ramps have exactly half-transition exposure per domain.
    All metadata is environment-only and must not enter optimizer/detector APIs.
    """

    def __init__(self, cfg: StreamConfig):
        cfg.validate()
        self.cfg = cfg
        self.steps: list[StepPlan] = []
        B, J, R = cfg.batch_size, cfg.num_domains, cfg.transition_steps
        target = cfg.total_steps // J
        transition_counts = []
        for s in range(R):
            weight = self._weight(s)
            incoming = math.floor(B * weight + 0.5)
            incoming = max(1, min(B - 1, incoming))
            transition_counts.append((B - incoming, incoming, weight))
        if R and (sum(x[0] for x in transition_counts) != B * R // 2 or
                  sum(x[1] for x in transition_counts) != B * R // 2):
            raise ValueError("Ramp/rounding breaks symmetric per-domain exposures")
        for domain in range(J):
            hold = target - (R // 2 if domain == 0 or domain == J - 1 else R)
            if hold < 0:
                raise ValueError("Negative stable hold: choose shorter transitions")
            self.steps.extend(StepPlan("hold", domain, domain, B, 0, 0.0, None)
                              for _ in range(hold))
            if domain < J-1:
                self.steps.extend(StepPlan("transition", domain, domain+1, out,
                                           inc, w, domain)
                                  for out, inc, w in transition_counts)
        self._validate()

    def _weight(self, s: int) -> float:
        R = self.cfg.transition_steps
        if R <= 0:
            raise ValueError("No transition in abrupt schedule")
        p = (s + 1) / (R + 1)
        if self.cfg.ramp == "linear":
            return p
        if self.cfg.ramp == "cosine":
            return 0.5 - 0.5 * math.cos(math.pi * p)
        a = self.cfg.ramp_power
        logodds = a * (math.log(p) - math.log1p(-p))
        return 1 / (1 + math.exp(-logodds)) if logodds >= 0 else (
            math.exp(logodds) / (1 + math.exp(logodds)))

    def _validate(self) -> None:
        cfg = self.cfg
        if len(self.steps) != cfg.total_steps:
            raise AssertionError("Schedule length mismatch")
        counts = [0] * cfg.num_domains
        for s in self.steps:
            if s.batch_size != cfg.batch_size:
                raise AssertionError("External batch size changed")
            counts[s.from_domain] += s.from_count
            counts[s.to_domain] += s.to_count
        expected = cfg.total_steps * cfg.batch_size // cfg.num_domains
        if counts != [expected] * cfg.num_domains:
            raise AssertionError(f"Unequal domain exposure: {counts}")

    @property
    def total_examples(self) -> int:
        return self.cfg.total_steps * self.cfg.batch_size

    def exposure_counts(self) -> list[int]:
        result = [0] * self.cfg.num_domains
        for s in self.steps:
            result[s.from_domain] += s.from_count
            result[s.to_domain] += s.to_count
        return result

    def transitions(self) -> list[dict]:
        result = []
        for i, s in enumerate(self.steps):
            if s.phase == "transition" and (i == 0 or self.steps[i-1].phase != "transition"):
                result.append({"index": s.transition_index, "start": i,
                               "end": i + self.cfg.transition_steps,
                               "from_domain": s.from_domain, "to_domain": s.to_domain})
        if self.cfg.transition_steps == 0:
            for i in range(1, len(self.steps)):
                if self.steps[i].from_domain != self.steps[i-1].from_domain:
                    result.append({"index": self.steps[i-1].from_domain, "start": i,
                                   "end": i, "from_domain": self.steps[i-1].from_domain,
                                   "to_domain": self.steps[i].from_domain})
        return result

    def __getitem__(self, idx: int) -> StepPlan:
        return self.steps[idx]

    def __len__(self) -> int:
        return len(self.steps)
