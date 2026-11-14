"""Independent no-detector and passive detector-only BGD controls."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .config import RunConfig


BGD_CONTROLS=("bgd_plain","bgd_passive_ema","bgd_passive_cusum")


def plan_bgd_controls(base: RunConfig, *, seeds: tuple[int,...]=(901,),
                      methods: tuple[str,...]=("bgd_plain","bgd_passive_ema")
                      ) -> list[RunConfig]:
    base.validate()
    methods,seeds=tuple(methods),tuple(seeds)
    if (not methods or len(set(methods)) != len(methods) or
            any(m not in BGD_CONTROLS for m in methods)):
        raise ValueError("Invalid or duplicate BGD control methods")
    if (not seeds or len(set(seeds)) != len(seeds) or
            any(isinstance(s,bool) or not isinstance(s,int) or s<0 for s in seeds)):
        raise ValueError("Invalid BGD control seeds")
    if base.bgd.optimizer != "bgd":
        raise ValueError("BGD control requires BGD optimizer")
    if "bgd_passive_cusum" in methods:
        det=base.detector
        if (det.mode != "proposal_cusum" or
                not det.calibration or not det.calibration_sha256 or
                not det.thresholds_calibrated or
                not det.audit_empirically_passed or not det.audit_sha256):
            raise ValueError("Passive CUSUM control requires frozen calibration and audit")
    result=[]
    for seed in seeds:
        stream=replace(base.stream,training_seed=seed,
                       transformation_seed=100000+seed)
        for name in methods:
            if name=="bgd_plain":
                detector=replace(base.detector, mode="off",enabled=False)
            elif name=="bgd_passive_ema":
                detector=replace(base.detector, mode="ema",enabled=True)
            else:
                detector=replace(base.detector, mode="proposal_cusum",enabled=True)
            cfg=replace(base,seed=seed,stream=stream,detector=detector,
                        diffusion=replace(base.diffusion,mode="none"),
                        output_dir=str(Path(base.output_dir)/"bgd_controls"/
                                       name/f"seed_{seed}"))
            cfg.validate()
            result.append(cfg)
    if len({cfg.digest() for cfg in result}) != len(result):
        raise AssertionError("Duplicate BGD control configurations")
    return result
