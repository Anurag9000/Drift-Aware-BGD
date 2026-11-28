"""Proposal-exact additive predictive-prior process variance.

q_max limits the *injected* variance, normalized by initial variance, at
each step; it never caps or reduces the current posterior variance.
"""
from __future__ import annotations
import math
import torch
from .config import DiffusionConfig


@torch.no_grad()
def apply_proposal_diffusion(optimizer, cfg: DiffusionConfig,
                             volatility: float) -> dict[str, float]:
    cfg.validate()
    if cfg.mode not in {"proposal_selective", "proposal_global", "proposal_constant",
                        "proposal_gate_power", "proposal_gate_inverse",
                        "proposal_gate_threshold", "proposal_gate_tensorwise"}:
        raise ValueError("Expected a proposal-exact diffusion mode")
    if not math.isfinite(float(volatility)) or not 0 <= volatility <= 1:
        raise ValueError("Volatility must be finite and within [0,1]")
    level = cfg.constant_level if cfg.mode == "proposal_constant" else volatility
    if level == 0 or cfg.strength == 0:
        optimizer.last_diffusion = 0.0
        return {"added_variance_mean": 0.0, "cap_fraction": 0.0,
                "active_fraction": 0.0, "mean_gate": 0.0,
                "gate_at_floor_fraction": 0.0,
                "gate_near_unit_fraction": 0.0,
                "gate_protected_fraction": 0.0}
    cap = cfg.max_added_variance_ratio
    total, capped, active, sum_gate, sum_q = 0, 0, 0, 0.0, 0.0
    floor_bound = 0
    near_unit = 0
    protected = 0
    for name, _ in optimizer.parameters:
        variance = optimizer.std[name].square()
        base = optimizer.initial_variance[name]
        if cfg.mode in {"proposal_selective","proposal_gate_power",
                        "proposal_gate_inverse","proposal_gate_threshold",
                        "proposal_gate_tensorwise"}:
            ratio = torch.clamp(variance / (base + 1e-30), min=0.0, max=1.0)
            if cfg.mode == "proposal_selective":
                gate = ratio.clamp(min=cfg.min_gate,max=1.)
            elif cfg.mode == "proposal_gate_power":
                gate = ratio.pow(cfg.exponent).clamp(min=cfg.min_gate,max=1.)
            elif cfg.mode == "proposal_gate_inverse":
                gate = (1.-ratio).clamp(min=cfg.min_gate,max=1.)
            elif cfg.mode == "proposal_gate_threshold":
                gate = torch.where(ratio >= cfg.gate_threshold,
                    torch.ones_like(ratio),torch.full_like(ratio,cfg.min_gate))
            else:
                gate = torch.full_like(ratio,
                    min(1.,max(cfg.min_gate,float(ratio.double().mean()))))
        else:
            gate = torch.ones_like(variance)
        raw = cfg.strength * level * gate
        q = base * raw.clamp(max=cap)
        if not (torch.isfinite(q).all() and (q >= 0).all()):
            raise FloatingPointError("Nonfinite or negative process variance")
        prior_variance = variance + q
        if not torch.isfinite(prior_variance).all():
            raise FloatingPointError("Nonfinite predictive-prior variance")
        optimizer.std[name].copy_(prior_variance.sqrt())
        total += q.numel()
        capped += int((raw >= cap).sum())
        active += int((q > 0).sum())
        sum_gate += float(gate.double().sum())
        floor_bound += int((gate <= cfg.min_gate + 1e-8).sum())
        near_unit += int((gate >= 0.90).sum())
        protected += int((gate < 0.50).sum())
        sum_q += float(q.double().sum())
    avg_q = sum_q / max(1, total)
    optimizer.last_diffusion = avg_q
    optimizer.cumulative_diffusion += sum_q
    return {
        "added_variance_mean": avg_q,
        "cap_fraction": capped / max(1, total),
        "active_fraction": active / max(1, total),
        "mean_gate": sum_gate / max(1, total),
        "gate_at_floor_fraction": floor_bound / max(1, total),
        "gate_near_unit_fraction": near_unit / max(1, total),
        "gate_protected_fraction": protected / max(1, total),
    }
