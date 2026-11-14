"""Normalized scientific design identity for defensible paired comparisons.

A paired method comparison may differ in optimizer/diffusion METHOD, random
seed and controlled drift-duration R, but not silently in learning rates,
detector thresholds, data generation, model, calibration or compute settings.

This is intentionally conservative. Comparisons requiring other intentional
differences (e.g. MC-budget or hidden-width ablations) should use separate,
explicit analysis protocols rather than bypassing this fingerprint.
"""
from __future__ import annotations
import hashlib
import json
from .config import RunConfig


def comparison_protocol_sha256(cfg: RunConfig) -> str:
    cfg.validate()
    d=cfg.as_dict()
    # Execution identity is not an experimental treatment.
    d.pop("seed")
    d.pop("output_dir")
    # Match runs on seed VALUE using the existing paired-seed gate; the
    # exact RNG initialization is intentionally not part of the design hash.
    d["stream"].pop("training_seed")
    d["stream"].pop("transformation_seed")
    # The studied independent variable is transition duration.
    d["stream"].pop("transition_steps")
    # The method family is the treatment; all *other* knobs stay fixed.
    d["diffusion"].pop("mode")
    if cfg.diffusion.matched_q_audit_sha256 is not None:
        # ONLY passed, frozen Q-matched suites intentionally compare
        # different strengths as part of the same controlled allocation
        # treatment; the shared audit SHA remains in the protocol.
        d["diffusion"].pop("strength")
    d["bgd"].pop("optimizer")
    encoded=json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def rate_severity_protocol_sha256(cfg: RunConfig) -> str:
    """Cross-rate/severity design identity for RQ1 mixed-effects inference.

    No other environment factors or detector hyperparameters may change.
    Unlike comparison_protocol_sha256, this removes exactly the two
    experimental factors (R and severity), in addition to method/seed.
    """
    cfg.validate()
    data=cfg.as_dict()
    data.pop("seed")
    data.pop("output_dir")
    for name in ("training_seed","transformation_seed",
                 "transition_steps","severity"):
        data["stream"].pop(name)
    data["diffusion"].pop("mode")
    data["bgd"].pop("optimizer")
    if cfg.diffusion.matched_q_audit_sha256 is not None:
        data["diffusion"].pop("strength")
    serialized=json.dumps(data,sort_keys=True,separators=(",",":"),
                          allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
