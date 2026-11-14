"""Focused VG-BGD gate studies; create plans, never run training."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path

from .config import RunConfig


GATE_STUDIES={
    "gate_shapes": "Original selective/global and four exploratory gates",
    "gate_floor": "Selective gate plasticity-floor sensitivity",
    "gate_strength": "Global versus selective process-variance strength",
    "gate_power": "Power-law gate exponent sensitivity",
    "gate_threshold": "Threshold gate cutoff sensitivity",
    "temporal_gating": "Causal identity/EMA/delay/hysteresis/burst timing of original selective Q",
}
SHAPES=("proposal_global","proposal_selective","proposal_gate_power",
        "proposal_gate_inverse","proposal_gate_threshold",
        "proposal_gate_tensorwise")


def _conditions(study: str):
    if study=="gate_shapes":
        for rate,severity,mode in product(
                (0,200,800),("mild","medium","strong"),SHAPES):
            yield (f"R{rate}-{severity}-{mode}",rate,severity,mode,{})
    elif study=="gate_floor":
        for floor in (0.,.05,.2):
            yield (f"floor{floor}",200,"strong","proposal_selective",
                   {"min_gate":floor})
    elif study=="gate_strength":
        for strength,mode in product((.00025,.001,.004),
                                     ("proposal_selective","proposal_global")):
            yield (f"strength{strength}-{mode}",200,"strong",mode,
                   {"strength":strength})
    elif study=="gate_power":
        for exponent in (.5,1.,2.,4.):
            yield (f"power{exponent}",200,"strong","proposal_gate_power",
                   {"exponent":exponent})
    elif study=="gate_threshold":
        for threshold in (.2,.5,.8):
            yield (f"threshold{threshold}",200,"strong","proposal_gate_threshold",
                   {"gate_threshold":threshold})
    elif study=="temporal_gating":
        # Original gate geometry and Q equation remain unchanged.
        # Temporal intervention changes only the causal voltage applied
        # at time t; equal alpha does NOT imply equal actual injected Q.
        for rate,temporal_mode in product(
                (0,200,800),
                ("identity","ema","delay","hysteresis","burst")):
            yield (f"R{rate}-{temporal_mode}",rate,"strong",
                   "proposal_selective",{"temporal_gate":temporal_mode})
    else:
        raise ValueError("Unknown gate study")


def plan_gate_study(base: RunConfig, *, study: str,
                    seeds: tuple[int,...]=(901,)) -> list[RunConfig]:
    base.validate()
    if study not in GATE_STUDIES:
        raise ValueError("Unknown gate study")
    seeds=tuple(seeds)
    if (not seeds or len(set(seeds))!=len(seeds) or
            any(isinstance(s,bool) or not isinstance(s,int) or s<0
                for s in seeds)):
        raise ValueError("Gate study requires distinct nonnegative integer seeds")
    detector=base.detector
    if (base.bgd.optimizer!="bgd" or base.bgd.backend!="original" or
            detector.mode!="proposal_cusum" or not detector.enabled or
            not detector.calibration_sha256 or not detector.thresholds_calibrated or
            not detector.audit_empirically_passed or not detector.audit_sha256 or
            not detector.closed_loop_empirically_passed or
            not detector.closed_loop_audit_sha256):
        raise ValueError("Gate studies require source-original BGD and independently frozen CUSUM audits")
    result=[]
    root=Path(base.output_dir)/"gate_studies"/study
    for seed,(factor,rate,severity,mode,opts) in product(
            seeds,_conditions(study)):
        stream=replace(base.stream,scenario="balanced",transition_steps=rate,
                       severity=severity,training_seed=seed,
                       transformation_seed=100000+seed)
        diffusion=replace(base.diffusion,mode=mode,**opts)
        cfg=replace(base,seed=seed,stream=stream,diffusion=diffusion,
                    output_dir=str(root/factor/f"seed_{seed}"))
        cfg.validate()
        result.append(cfg)
    if len({x.digest() for x in result})!=len(result):
        raise AssertionError("Gate plan generated duplicate run identities")
    return result
