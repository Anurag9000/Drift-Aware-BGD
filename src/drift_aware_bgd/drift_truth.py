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
    population_joint_tv: float | None = None
    population_truth_measure: str | None = None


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
        self.gaussian_pair_tv = None
        if cfg.name == "gaussian":
            from .gaussian_benchmark import gaussian_joint_kl_tv
            self.gaussian_pair_tv = {
                (a,b):gaussian_joint_kl_tv(cfg,a,b)["joint_total_variation"]
                for a in range(cfg.num_domains)
                for b in range(a+1,cfg.num_domains)
            }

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

    def _gaussian_population_rate(
        self, current: list[float], previous: list[float],
    ) -> tuple[float | None, str | None]:
        if self.gaussian_pair_tv is None:
            return None, None
        # With a common two-source support, P_t=(1-w_t)P_A+w_t P_B.
        # Exact joint TV(P_t,P_{t-1}) = |w_t-w_{t-1}| TV(P_A,P_B).
        # Identical source-mixture weights imply exactly zero observable
        # population drift, even when three or more domains are present.
        if all(abs(now-old)<=1e-12 for now,old in zip(current,previous)):
            return 0.0, "population_gaussian_joint_xy_tv_per_batch"
        support=[j for j,(now,old) in enumerate(zip(current,previous))
                 if abs(now)>1e-10 or abs(old)>1e-10]
        if len(support)<=1:
            return 0.0, "population_gaussian_joint_xy_tv_per_batch"
        if len(support)==2:
            a,b=support
            return (abs(current[a]-previous[a])*self.gaussian_pair_tv[a,b],
                    "population_gaussian_joint_xy_tv_per_batch")
        # More than two Gaussian components have no simple pairwise
        # reduction; never mislabel latent-source TV as exact data TV.
        return None, "unavailable_gaussian_joint_mixture_multi_source"

    def at(self, index: int) -> DriftTruthStep:
        if not 0 <= index < self.cfg.total_steps:
            raise IndexError("Outside environment trajectory")
        # The balanced scheduler also interpolates physical angles for
        # continuous-rotation datasets; its rate is angular, not source-TV.
        if self.cfg.scenario == "trajectory" or self.cfg.name in {
                "continuous_rotation", "synthetic_rotation"}:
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
        joint_tv, joint_measure = self._gaussian_population_rate(probs,previous)
        return DriftTruthStep(
            rate=rate,
            measure="latent_source_id_total_variation_per_batch",
            domain_probabilities=probs,
            rotation_degrees=None,
            population_joint_tv=joint_tv,
            population_truth_measure=joint_measure,
        )
