"""Custom recurrence and fixed-H scheduling, with evaluator-only visit provenance."""
import math
from .schedule import StepPlan, BalancedSchedule


class VisitSequenceSchedule:
    """Deliberately nonbalanced exposure, unlike BalancedSchedule."""

    def __init__(self, cfg):
        cfg.validate()
        self.cfg = cfg
        if cfg.scenario == "fixed_hold":
            domains = tuple(range(cfg.num_domains))
            holds = (cfg.fixed_hold_steps,) * cfg.num_domains
        elif cfg.scenario == "custom_visits":
            domains, holds = tuple(cfg.visit_domains), tuple(cfg.visit_holds)
        else:
            raise ValueError("Invalid visit schedule scenario")
        B, R = cfg.batch_size, cfg.transition_steps
        self.steps: list[StepPlan] = []
        for visit, (domain, hold) in enumerate(zip(domains, holds)):
            self.steps.extend(
                StepPlan("hold", domain, domain, B, 0, 0.0, None)
                for _ in range(hold))
            if visit + 1 < len(domains):
                for s in range(R):
                    w = BalancedSchedule._weight(self, s)
                    incoming = min(B-1, max(1, math.floor(B*w+0.5)))
                    self.steps.append(StepPlan(
                        "transition", domain, domains[visit+1],
                        B-incoming, incoming, w, visit))
        if len(self.steps) != cfg.total_steps:
            raise AssertionError("Invalid visit schedule length")

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, idx):
        return self.steps[idx]

    def exposure_counts(self):
        counts = [0] * self.cfg.num_domains
        for s in self.steps:
            counts[s.from_domain] += s.from_count
            counts[s.to_domain] += s.to_count
        return counts

    def transitions(self):
        events = []
        if self.cfg.transition_steps:
            for idx, s in enumerate(self.steps):
                if s.phase == "transition" and (
                        idx == 0 or self.steps[idx-1].phase != "transition"):
                    events.append({
                        "index": s.transition_index, "start": idx,
                        "end": idx+self.cfg.transition_steps,
                        "from_domain": s.from_domain, "to_domain": s.to_domain})
        else:
            for idx in range(1, len(self.steps)):
                prev, cur = self.steps[idx-1], self.steps[idx]
                if prev.from_domain != cur.from_domain:
                    events.append({
                        "index": len(events), "start": idx, "end": idx,
                        "from_domain": prev.from_domain,
                        "to_domain": cur.from_domain})
        return events
