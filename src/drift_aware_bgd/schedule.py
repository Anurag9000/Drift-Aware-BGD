"""Strict exposure-balanced finite streaming schedules for controlled distribution drift."""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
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
        if cfg.batch_pure_mixture and R:
            # Independent schedule RNG; mirrored Bernoulli draws preserve exact exposure.
            rng=random.Random(cfg.training_seed+76193)
            pure=[int(rng.random()<transition_counts[s][2]) for s in range(R//2)]
            pure+= [1-v for v in reversed(pure)]
            transition_counts=[(B*(1-v),B*v,w) for v,(_,_,w) in zip(pure,transition_counts)]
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


class ScenarioSchedule:
    """Clearly labeled non-balanced stress scenarios, no equal-exposure claim."""

    def __init__(self, cfg: StreamConfig):
        cfg.validate()
        self.cfg = cfg
        self.steps: list[StepPlan] = []
        T, B, R = cfg.total_steps, cfg.batch_size, cfg.transition_steps
        if cfg.scenario in {"stationary", "stationary_chunks", "stationary_noise"}:
            domains = [cfg.stationary_domain]
        elif cfg.scenario == "pulse":
            domains = [0, 1, 0]
        elif cfg.scenario == "recurrence":
            domains = ([0, 1, 0] if cfg.num_domains == 2 else
                       [0, 1, 2, 0] + list(range(3, cfg.num_domains)))
        elif cfg.scenario == "rapid_switch":
            domains = [i % 2 for i in range(cfg.switch_count+1)]
        elif cfg.scenario == "trajectory":
            domains = list(range(cfg.num_domains))
        else:
            raise ValueError("Unknown stress-scenario type")
        available = T - max(0, len(domains)-1)*R
        if available < len(domains):
            raise ValueError("Insufficient time for scenario holds and transitions")
        base_hold = available // len(domains)
        holds = [base_hold]*len(domains)
        holds[-1] += available-sum(holds)
        if cfg.scenario == "pulse":
            desired = min(cfg.pulse_steps, available-2)
            outer = available-desired
            holds = [outer//2, desired, outer-outer//2]
        for pos, domain in enumerate(domains):
            self.steps.extend(StepPlan("hold", domain, domain, B, 0, 0.0, None)
                              for _ in range(holds[pos]))
            if pos+1 < len(domains):
                next_domain = domains[pos+1]
                for s in range(R):
                    w = BalancedSchedule._weight(self, s)
                    if cfg.scenario == "trajectory":
                        outgoing, incoming = B, 0
                    else:
                        incoming = min(B-1, max(1, math.floor(B*w+0.5)))
                        outgoing = B-incoming
                    self.steps.append(StepPlan("transition", domain, next_domain,
                                               outgoing, incoming, w, pos))
        if len(self.steps) != T or any(s.batch_size != B for s in self.steps):
            raise AssertionError("Stress schedule length/batch inconsistency")

    def __getitem__(self, index: int) -> StepPlan:
        return self.steps[index]

    def __len__(self) -> int:
        return len(self.steps)

    def exposure_counts(self) -> list[int]:
        counts = [0]*self.cfg.num_domains
        for step in self.steps:
            counts[step.from_domain] += step.from_count
            counts[step.to_domain] += step.to_count
        return counts

    def transitions(self) -> list[dict]:
        result = []
        if self.cfg.transition_steps:
            for idx, step in enumerate(self.steps):
                if step.phase == "transition" and (
                        idx == 0 or self.steps[idx-1].phase != "transition"):
                    result.append({"index": step.transition_index, "start": idx,
                                   "end": idx+self.cfg.transition_steps,
                                   "from_domain": step.from_domain,
                                   "to_domain": step.to_domain})
        else:
            for i in range(1, len(self.steps)):
                if self.steps[i].from_domain != self.steps[i-1].from_domain:
                    result.append({"index": len(result), "start": i, "end": i,
                                   "from_domain": self.steps[i-1].from_domain,
                                   "to_domain": self.steps[i].from_domain})
        return result


def make_schedule(cfg: StreamConfig):
    if cfg.scenario == "balanced":
        return BalancedSchedule(cfg)
    if cfg.scenario in {"fixed_hold", "custom_visits"}:
        from .visit_schedule import VisitSequenceSchedule
        return VisitSequenceSchedule(cfg)
    if cfg.scenario == "paper_profile":
        from .paper_profile import OriginalPaperSchedule
        return OriginalPaperSchedule(cfg)
    return ScenarioSchedule(cfg)
