"""Causal detector evidence-subset stationary calibration plans.

Each CUSUM signal subset gets its own fixed policy, normalization sources,
independent threshold holdouts and out-of-selection stationary audit sources.
No test observations or hidden change events are consulted at planning time.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .config import RunConfig


SIGNAL_VARIANTS = {
    "surprise": (1.,0.,0.),
    "posterior_kl": (0.,1.,0.),
    "gradient": (0.,0.,1.),
    "surprise_kl": (.5,.5,0.),
    "surprise_gradient": (.5,0.,.5),
    "kl_gradient": (0.,.5,.5),
    "full": (.5,.25,.25),
}

STAGE_SEEDS = {
    "normalizer": (9701,),
    "threshold": (9703,9704,9705),
    "passive_audit": (9706,9707),
}


def plan_detector_calibration(
    base: RunConfig, *, stage: str,
    variants: tuple[str,...] = tuple(SIGNAL_VARIANTS),
    seeds: tuple[int,...] | None = None,
) -> list[RunConfig]:
    """Create disabled-detector original BGD stationary source runs.

    The selected CUSUM weights remain in detector configuration and the
    resulting source artifacts. Each fitted detector must later be separately
    frozen and independently audited; this function claims no calibration
    or passed false-alarm evidence by itself.
    """
    base.validate()
    if stage not in STAGE_SEEDS:
        raise ValueError("Unknown stationary calibration role")
    variants=tuple(variants)
    seeds=tuple(STAGE_SEEDS[stage] if seeds is None else seeds)
    if (not variants or len(set(variants))!=len(variants) or
            any(v not in SIGNAL_VARIANTS for v in variants)):
        raise ValueError("Unknown or duplicate detector variants")
    if (not seeds or len(set(seeds))!=len(seeds) or
            any(isinstance(s,bool) or not isinstance(s,int) or s < 0
                for s in seeds)):
        raise ValueError("Invalid calibration seed allocation")
    if (base.bgd.optimizer!="bgd" or base.bgd.backend!="original" or
            base.model.source_architecture!="original" or
            base.model.initialization!="legacy_xavier" or
            base.model.hidden_dim!=200 or base.stream.name!="permuted"):
        raise ValueError("Stationary CUSUM source must be original BGD 200x200 Permuted-MNIST")
    jobs=[]
    for variant in variants:
        for seed in seeds:
            weights=SIGNAL_VARIANTS[variant]
            det=replace(
                base.detector, enabled=False, mode="proposal_cusum",
                calibration=None, calibration_sha256=None,
                thresholds_calibrated=False,
                audit_empirically_passed=False, audit_sha256=None,
                closed_loop_empirically_passed=False,
                closed_loop_audit_sha256=None,
                cusum_weights=weights,
            )
            stream=replace(
                base.stream, scenario="stationary", transition_steps=0,
                training_seed=seed,
            )
            cfg=replace(
                base, seed=seed, detector=det,
                diffusion=replace(base.diffusion,mode="none"),
                stream=stream,
                output_dir=str(Path(base.output_dir)/"detector_calibrations"/
                               variant/stage/f"seed_{seed}"),
            )
            cfg.validate()
            jobs.append(cfg)
    if len({j.digest() for j in jobs})!=len(jobs):
        raise AssertionError("Duplicate detector calibration jobs")
    return jobs


PERSISTENCE_VARIANTS={"persistent":False,"instantaneous":True}


def plan_persistence_calibration(
    base: RunConfig, *, stage: str,
    variants: tuple[str,...]=tuple(PERSISTENCE_VARIANTS),
    seeds: tuple[int,...] | None=None,
) -> list[RunConfig]:
    """Plan independent surprise-only CUSUM versus one-batch evidence sources.

    Both policies consume identical types of stationary prequential
    diagnostics. They require separate threshold selection/audit because
    accumulating and nonaccumulating alarms have different false-alarm laws.
    """
    variants=tuple(variants)
    if (not variants or len(set(variants))!=len(variants) or
            any(v not in PERSISTENCE_VARIANTS for v in variants)):
        raise ValueError("Unknown or duplicate detector persistence variants")
    result=[]
    for variant in variants:
        policy=replace(base,detector=replace(base.detector,
                       cusum_instantaneous=PERSISTENCE_VARIANTS[variant]))
        planned=plan_detector_calibration(
            policy,stage=stage,variants=("surprise",),seeds=seeds)
        for cfg in planned:
            output=(Path(base.output_dir)/"persistence_calibrations"/
                    variant/stage/f"seed_{cfg.seed}")
            result.append(replace(cfg,output_dir=str(output)))
    if len({cfg.digest() for cfg in result})!=len(result):
        raise AssertionError("Duplicate persistence calibration configurations")
    return result
