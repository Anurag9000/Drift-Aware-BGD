"""Exploratory drift treatment matrices for INDEPENDENTLY FROZEN CUSUM policies.

Never mutate detector signal weights, KL evidence basis or temporal
persistence inside this planner. Each variant must be independently
calibrated and pass stationary passive/active audits before planning.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import re

from .config import RunConfig
from .seed_splits import assert_reserved_seed_separation

POLICY_METHODS = ("none", "proposal_selective", "proposal_global")
DEFAULT_RATES = (0, 50, 200, 800, 3200)
DEFAULT_SEVERITIES = ("mild", "medium", "strong")


def _policy_identity(base: RunConfig) -> str:
    detector=base.detector
    fields={
        "cusum_weights":detector.cusum_weights,
        "cusum_instantaneous":detector.cusum_instantaneous,
        "kl_evidence_basis":detector.kl_evidence_basis,
        "cusum_kappa":detector.cusum_kappa,
        "cusum_low":detector.cusum_low,
        "cusum_high":detector.cusum_high,
        "cusum_fast_decay":detector.cusum_fast_decay,
        "cusum_slow_decay":detector.cusum_slow_decay,
        "calibration_sha256":detector.calibration_sha256,
        "audit_sha256":detector.audit_sha256,
        "closed_loop_audit_sha256":detector.closed_loop_audit_sha256,
    }
    return hashlib.sha256(json.dumps(fields,sort_keys=True,
        separators=(",",":")).encode("utf-8")).hexdigest()


def _require_frozen_policy(base: RunConfig) -> None:
    cfg=base
    d=cfg.detector
    if (cfg.bgd.optimizer!="bgd" or cfg.bgd.backend!="original" or
            cfg.model.backbone!="mlp" or
            cfg.model.source_architecture!="original" or
            cfg.model.initialization!="legacy_xavier" or
            cfg.model.hidden_dim!=200 or
            cfg.stream.name!="permuted" or cfg.stream.scenario!="balanced"):
        raise ValueError("CUSUM trials require source-original BGD with balanced Permuted-MNIST")
    if (d.mode!="proposal_cusum" or not d.enabled or not d.calibration or
            not d.calibration_sha256 or not d.thresholds_calibrated or
            d.threshold_holdout_runs<3 or d.threshold_holdout_steps<3000 or
            not d.audit_empirically_passed or not d.audit_sha256 or
            not d.closed_loop_empirically_passed or not d.closed_loop_audit_sha256):
        raise ValueError(
            "CUSUM variant must have frozen normalization, thresholds, "
            "independent stationary audit and closed-loop audit")


def plan_cusum_treatments(base: RunConfig, *, variant: str,
                          seeds: tuple[int,...]=(901,),
                          rates: tuple[int,...]=DEFAULT_RATES,
                          severities: tuple[str,...]=DEFAULT_SEVERITIES,
                          methods: tuple[str,...]=("none","proposal_selective")
                          ) -> list[RunConfig]:
    """Produce independently seeded paired perturbation trials, no training."""
    base.validate()
    _require_frozen_policy(base)
    if (not isinstance(variant,str) or
            re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",variant) is None):
        raise ValueError("Detector-variant label must be a safe nonempty identifier")
    seeds,rates,severities,methods=(
        tuple(seeds),tuple(rates),tuple(severities),tuple(methods))
    for name,seq in (("seed",seeds),("rate",rates),
                     ("severity",severities),("method",methods)):
        if not seq or len(set(seq))!=len(seq):
            raise ValueError(f"Duplicate or empty {name} conditions")
    for seed in seeds:
        if isinstance(seed,bool) or not isinstance(seed,int) or seed<0:
            raise ValueError("Seed must be nonnegative integer")
        assert_reserved_seed_separation(seed,seed,role="engineering")
    for r in rates:
        if (isinstance(r,bool) or not isinstance(r,int) or r<0 or r%2 or
                r>base.stream.total_steps//base.stream.num_domains):
            raise ValueError("Invalid transition rate for frozen balanced stream")
    if any(s not in DEFAULT_SEVERITIES for s in severities):
        raise ValueError("Unknown severity")
    if any(m not in POLICY_METHODS for m in methods):
        raise ValueError("Unknown CUSUM treatment diffusion policy")
    policy=_policy_identity(base)
    root=Path(base.output_dir)/"cusum_policy_trials"/variant/policy[:16]
    jobs=[]
    for seed,severity,rate,method in product(
            seeds,severities,rates,methods):
        stream=replace(base.stream,scenario="balanced",severity=severity,
                       transition_steps=rate,
                       training_seed=seed,transformation_seed=100000+seed)
        cfg=replace(base,seed=seed,stream=stream,
                    diffusion=replace(base.diffusion,mode=method),
                    output_dir=str(root/severity/f"R{rate}"/f"seed_{seed}"/method))
        cfg.validate()
        jobs.append(cfg)
    if len({j.digest() for j in jobs})!=len(jobs):
        raise AssertionError("CUSUM plan has duplicate scientific configurations")
    return jobs


def detector_policy_label(cfg: RunConfig) -> dict:
    """Record exactly what changes between independently calibrated policies."""
    cfg.validate()
    d=cfg.detector
    return {"policy_identity":_policy_identity(cfg),
            "weights":list(d.cusum_weights),
            "instantaneous":d.cusum_instantaneous,
            "kl_evidence_basis":d.kl_evidence_basis,
            "calibration_sha256":d.calibration_sha256,
            "passive_audit_sha256":d.audit_sha256,
            "closed_loop_audit_sha256":d.closed_loop_audit_sha256}
