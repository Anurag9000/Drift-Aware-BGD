"""Repeated-step original-versus-independent BGD numerical parity audit.

The independent implementation and the unmodified pinned author optimizer
consume identical initial weights, input minibatches and private MC random
streams. This test does not claim original paper accuracy reproduction.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from torch import nn

from .config import BGDConfig, DiffusionConfig, ModelConfig
from .optim import DiagonalBGD
from .training import bgd_train_step
from .upstream_adapter import (
    OriginalBGDAdapter, construct_reference_mlp, original_bgd_class,
)
from .provenance import source_fingerprint


def sequential_bgd_parity(
    *, seed: int=43, updates: int=8, mc_samples: int=3,
    batch_size: int=7, backbone: str="toy",
    atol: float=2e-6, rtol: float=2e-5,
) -> dict:
    if (any(isinstance(x,bool) or not isinstance(x,int) or x<1
            for x in (updates,mc_samples,batch_size)) or
            isinstance(seed,bool) or not isinstance(seed,int) or seed<0):
        raise ValueError("Invalid numerical-parity seed, update or MC settings")
    if backbone not in {"toy","original_mnist_mlp"}:
        raise ValueError("Unsupported BGD numerical-parity backbone")
    if (any(isinstance(x,bool) or not isinstance(x,(int,float)) or
            not math.isfinite(x) or x<0 for x in (atol,rtol)) or
            atol+rtol<=0):
        raise ValueError("Numerical parity requires positive finite tolerance")
    torch.manual_seed(seed)
    if backbone=="toy":
        dim,classes=8,3
        model=nn.Sequential(nn.Linear(dim,9),nn.Tanh(),
                            nn.Linear(9,classes))
    else:
        dim,classes=1024,10
        model=construct_reference_mlp(ModelConfig(
            input_dim=1024,hidden_dim=200,num_classes=10,
            backbone="mlp",source_architecture="original",
            initialization="legacy_xavier"))
    reference_model=copy.deepcopy(model)
    cfg=BGDConfig(std_init=.06,mean_eta=1.,
                  mc_samples=mc_samples,prediction_samples=2)
    independent=DiagonalBGD(model,cfg)
    author=OriginalBGDAdapter(reference_model,cfg)
    # Calling the pinned-source loader verifies the exact Git blob SHA1.
    original_bgd_class()
    rng_a=torch.Generator().manual_seed(seed+100_000)
    rng_b=torch.Generator().manual_seed(seed+100_000)
    input_rng=torch.Generator().manual_seed(seed+200_000)
    zero_diffusion=DiffusionConfig(mode="none")
    observations=[]
    all_passed=True
    for step in range(1,updates+1):
        samples=torch.randn((batch_size,dim),generator=input_rng)
        targets=torch.randint(classes,(batch_size,),generator=input_rng)
        zero_a=independent.apply_diffusion(zero_diffusion,volatility=1.0)
        zero_b=author.apply_diffusion(zero_diffusion,volatility=1.0)
        if zero_a["added_variance_mean"]!=0. or zero_b["added_variance_mean"]!=0.:
            raise AssertionError("Null process diffusion was not a strict no-op")
        bgd_train_step(model,independent,samples,targets,rng_a)
        bgd_train_step(reference_model,author,samples,targets,rng_b)
        discrepancies=[]
        for field in ("mean","std","last_g"):
            for name in independent.mean:
                left=getattr(independent,field)[name]
                right=getattr(author,field)[name]
                diff=(left-right).abs()
                relative=(diff/right.abs().clamp_min(1e-8))
                passed=bool(torch.allclose(left,right,atol=atol,rtol=rtol))
                discrepancies.append({
                    "field":field,"parameter":name,
                    "max_absolute_error":float(diff.max()),
                    "max_relative_error":float(relative.max()),
                    "passed":passed,
                })
        passed=all(x["passed"] for x in discrepancies)
        all_passed=all_passed and passed
        observations.append({
            "step":step,"passed":passed,
            "max_absolute_error":max(x["max_absolute_error"]
                                     for x in discrepancies),
            "max_relative_error":max(x["max_relative_error"]
                                     for x in discrepancies),
            "per_tensor":discrepancies,
            "independent_samples_taken":independent.mc_taken,
            "original_samples_taken":author.mc_taken,
        })
    return {
        "schema":"drift-bgd-sequential-author-parity-v1",
        "status":"passed" if all_passed else "failed",
        "all_steps_passed":all_passed,
        "seed":seed,"updates":updates,"mc_samples":mc_samples,
        "batch_size":batch_size,"backbone":backbone,
        "atol":float(atol),"rtol":float(rtol),
        "source_fingerprint":source_fingerprint(),
        "pinned_optimizer":"upstream/bgd_original/optimizers_lib/bgd_optimizer.py",
        "null_process_noise_verified":True,
        "per_step":observations,
        "caveat":(
            "Numerical update parity on synthetic minibatches, not author "
            "dataset pipeline or end-to-end paper-result parity"),
    }


def export_sequential_bgd_parity(output: str | Path,**kwargs) -> dict:
    report=sequential_bgd_parity(**kwargs)
    out=Path(output)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as file:
        file.write(json.dumps(report,sort_keys=True,indent=2,
                              allow_nan=False)+"\n")
    if not report["all_steps_passed"]:
        raise AssertionError(f"Original BGD parity failed; see {out}")
    return report
