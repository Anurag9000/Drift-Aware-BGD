"""Evaluator-only nominal distribution trajectory and rate-of-change proxy.

The learner must NEVER import this module or receive its outputs. The true
source-mixture variation is 1/2||p_t-p_(t-1)||_1, which is exact total variation
over latent *source-domain IDs*, not necessarily over image distributions.
For continuous rotation, rate is absolute angular change normalized by the
experiment's maximum absolute angle. The quantities must not be pooled as if
they were the same physical measure.
"""
from __future__ import annotations
from dataclasses import dataclass
from .config import StreamConfig


@dataclass(frozen=True)
class DriftTruthStep:
    rate: float
    measure: str
    domain_probabilities: list[float] | None
    rotation_degrees: float | None


class DriftTruth:
    def __init__(self, cfg: StreamConfig, schedule):
        cfg.validate()
        if len(schedule) != cfg.total_steps:
            raise ValueError("Schedule length must equal the environment's total steps")
        self.cfg = cfg
        self.schedule = schedule
        default_max = {"mild": 15.0, "medium": 45.0, "strong": 90.0}[cfg.severity]
        self.angles = (list(cfg.rotation_angles) if cfg.rotation_angles else
                       [default_max*d/(cfg.num_domains-1)
                        for d in range(cfg.num_domains)])
        self.angle_max = max(self.angles)-min(self.angles)

    def _domain_probs(self, index: int) -> list[float]:
        if self.cfg.scenario == "paper_profile":
            return [float(x) for x in self.schedule.probs[index].tolist()]
        plan = self.schedule[index]
        weights = [0.0] * self.cfg.num_domains
        weights[plan.from_domain] += plan.from_count / self.cfg.batch_size
        weights[plan.to_domain] += plan.to_count / self.cfg.batch_size
        if abs(sum(weights) - 1.0) > 1e-10:
            raise AssertionError("Environment nominal probabilities do not sum to one")
        return weights

    def _angle(self, index: int) -> float:
        plan = self.schedule[index]
        return ((1-plan.weight)*self.angles[plan.from_domain] +
                plan.weight*self.angles[plan.to_domain])

    def at(self, index: int) -> DriftTruthStep:
        if not 0 <= index < self.cfg.total_steps:
            raise IndexError("Outside environment trajectory")
        if self.cfg.scenario == "trajectory":
            angle = self._angle(index)
            earlier = self._angle(index-1) if index else angle
            return DriftTruthStep(
                rate=abs(angle-earlier)/max(self.angle_max, 1e-12),
                measure="normalized_rotation_degrees_per_batch",
                domain_probabilities=None,
                rotation_degrees=angle,
            )
        probs = self._domain_probs(index)
        previous = self._domain_probs(index-1) if index else probs
        rate = 0.5 * sum(abs(a-b) for a,b in zip(probs, previous))
        return DriftTruthStep(
            rate=rate,
            measure="latent_source_id_total_variation_per_batch",
            domain_probabilities=probs,
            rotation_degrees=None,
        )
