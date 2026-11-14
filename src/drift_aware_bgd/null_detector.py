"""Scientific no-detector control; no gradient or posterior-KL diagnostics."""
from __future__ import annotations
import math
from .detector import Detection


class NullDetector:
    def __init__(self, cfg):
        cfg.validate()
        if cfg.mode != "off" or cfg.enabled:
            raise ValueError("NullDetector requires disabled mode=off")
        self.steps = 0
        self.last_kl = None
        self.last_conflict = None

    def observe(self, surprise: float) -> Detection:
        if not math.isfinite(float(surprise)):
            raise FloatingPointError("Nonfinite prequential surprise")
        self.steps += 1
        return Detection(0.0, False, False, 0.0, 0.0, 0.0, None)

    def update_gradient(self, gradients):
        return None

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or set(state) != {"steps"}:
            raise ValueError("Invalid null-detector checkpoint")
        n = state["steps"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("Invalid no-detector step count")
        self.steps = n
