"""Proposal-exact additive predictive-prior process variance.

q_max limits the *injected* variance, normalized by initial variance, at
each step. Optional follow-up caps limit only new diffusion, never reduce
existing posterior variance. The lifetime budget is in total initial-variance
units and uses the already-checkpointed optimizer.cumulative_diffusion.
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
                "gate_protected_fraction": 0.0, "relative_variance_mean": 0.0,
                "precision_discount_mean": 0.0, "precision_discount_max": 0.0,
                "entropy_increase_mean": 0.0, "process_noise_kl_mean": 0.0,
                "budget_scale": 1.0}
    cap = cfg.max_added_variance_ratio
    total, capped, active, sum_gate, sum_q = 0, 0, 0, 0.0, 0.0
    floor_bound = 0
    near_unit = 0
    protected = 0
    pending = []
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
        if cfg.max_precision_discount is not None:
            delta = cfg.max_precision_discount
            q = torch.minimum(q, variance * (delta / (1.0-delta)))
        if cfg.max_prior_variance_ratio is not None:
            q = torch.minimum(q, (base * cfg.max_prior_variance_ratio - variance).clamp_min(0))
        pending.append((name, variance, q))
        total += q.numel()
        capped += int((raw >= cap).sum())
        sum_gate += float(gate.double().sum())
        floor_bound += int((gate <= cfg.min_gate + 1e-8).sum())
        near_unit += int((gate >= 0.90).sum())
        protected += int((gate < 0.50).sum())
    budget_scale = 1.0
    if cfg.max_cumulative_variance_ratio is not None:
        initial_total = sum(float(v.double().sum()) for v in optimizer.initial_variance.values())
        remaining = max(0.0, cfg.max_cumulative_variance_ratio * initial_total - optimizer.cumulative_diffusion)
        proposed = sum(float(q.double().sum()) for _, _, q in pending)
        if proposed > 0:
            budget_scale = min(1.0, remaining / proposed)
    rel_sum = precision_sum = entropy_sum = kl_sum = precision_max = 0.0
    # Validate the whole proposed intervention before mutating any parameter.
    updated = []
    for name, variance, q in pending:
        q = q * budget_scale
        prior_variance = variance + q
        if not torch.isfinite(prior_variance).all() or not (prior_variance > 0).all():
            raise FloatingPointError("Invalid predictive-prior variance")
        updated.append((name, torch.where(q > 0, prior_variance.sqrt(), optimizer.std[name])))
        active += int((q > 0).sum())
        sum_q += float(q.double().sum())
        ratio = q.double() / variance.double().clamp_min(1e-300)
        discount = ratio / (1 + ratio)
        log_ratio = torch.log1p(ratio)
        rel_sum += float(ratio.sum())
        precision_sum += float(discount.sum())
        precision_max = max(precision_max, float(discount.max()))
        entropy_sum += float((0.5*log_ratio).sum())
        kl_sum += float((0.5*(ratio-log_ratio)).sum())
    for name, std in updated:
        optimizer.std[name].copy_(std)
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
        "relative_variance_mean": rel_sum / max(1, total),
        "precision_discount_mean": precision_sum / max(1, total),
        "precision_discount_max": precision_max,
        "entropy_increase_mean": entropy_sum / max(1, total),
        "process_noise_kl_mean": kl_sum / max(1, total),
        "budget_scale": budget_scale,
    }
