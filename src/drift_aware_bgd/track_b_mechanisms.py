"""Track B diagnostic interventions; never process-noise adaptation.

Standard settings return unchanged labels and draw from the existing optimizer.
All nonstandard settings are included in scientific configuration identity.
"""
from __future__ import annotations
import torch
from .upstream_adapter import OriginalBGDAdapter


def domain_labels(cfg, labels: torch.Tensor, domain: int) -> torch.Tensor:
    if cfg.name == "gaussian" and cfg.track_b_gaussian_kind == "conditional_cycle":
        return (labels + domain) % 10
    return labels


def corruption_mask(cfg, step: int, count: int):
    if not (cfg.track_b_label_rate and
            cfg.track_b_label_start <= step < cfg.track_b_label_start + cfg.track_b_label_steps):
        return None, None
    # Counter-based private RNG, exactly replayable across checkpoint/resume.
    rng = torch.Generator().manual_seed((cfg.training_seed + 817_231 + 1_000_003*step) % (2**63-1))
    mask = torch.rand(count, generator=rng) < cfg.track_b_label_rate
    offset = torch.randint(1, 10, (count,), generator=rng)
    return mask, offset


def corruption_count(cfg, step: int, count: int) -> int:
    mask, _ = corruption_mask(cfg, step, count)
    return int(mask.sum()) if mask is not None else 0


def corrupt_labels(cfg, labels: torch.Tensor, step: int):
    mask, offset = corruption_mask(cfg, step, len(labels))
    if mask is None:
        return labels, 0
    mask, offset = mask.to(labels.device), offset.to(labels.device)
    return torch.where(mask, (labels + offset) % 10, labels), int(mask.sum())


@torch.no_grad()
def training_draw(opt, rng, sample_index: int, previous_eps):
    cfg = getattr(opt, "cfg", None)
    if getattr(cfg, "track_b_variant", "standard") == "mean_only":
        opt.set_to_mean()
        return {n: torch.zeros_like(p) for n, p in opt.parameters}
    if getattr(cfg, "track_b_sampling", "independent") == "antithetic" and sample_index % 2:
        if previous_eps is None:
            raise RuntimeError("Missing first antithetic draw")
        eps = {n: -v for n, v in previous_eps.items()}
        for n, p in opt.parameters:
            p.copy_(opt.mean[n] + opt.std[n] * eps[n])
        return eps
    return opt.sample_into_model(rng)


class TrackBDiagnosticBGD(OriginalBGDAdapter):
    """Controlled ablations of original BGD; not proposed learning algorithms.

    frozen_std: keep initialized std and retain posterior sampling.
    uniform_mean: replace only mean-update v_i by the global average variance;
                  preserve learned std updates and sampling.
    mean_only: deterministic training at posterior mean, frozen initial std
               remains available for separately labeled predictive inference.
    """
    @torch.no_grad()
    def step(self):
        if self.mc_taken != self.cfg.mc_samples:
            raise RuntimeError("Incomplete MC aggregation")
        variant = self.cfg.track_b_variant
        if variant not in {"frozen_std", "uniform_mean", "mean_only"}:
            raise ValueError("Not a diagnostic variant")
        common = None
        if variant == "uniform_mean":
            common = sum(v.square().sum() for v in self.std.values()) / sum(
                v.numel() for v in self.std.values())
        for n, _ in self.parameters:
            g = self.acc_g[n] / self.mc_taken
            h = self.acc_h[n] / self.mc_taken
            sigma = self.std[n]
            variance = common if common is not None else sigma.square()
            self.mean[n].add_(-self.cfg.mean_eta * variance * g)
            if variant == "uniform_mean":
                sigma.copy_(sigma * torch.exp(-torch.asinh(sigma*h/2)))
            self.last_g[n].copy_(g)
            self.acc_g[n].zero_()
            self.acc_h[n].zero_()
        self.mc_taken = 0
        self._upstream.mc_iters_taken = 0
        self._bind_storage()
        self.assert_finite()
        self.set_to_mean()
