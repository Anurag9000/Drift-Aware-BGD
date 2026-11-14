"""Pinned 2019 BGD author's five inference-rule semantics.

The historical NNTrainer distinguishes:
 map         - posterior mean weights, one forward
 test_mc     - average individual sampled-weight accuracies
 committee   - majority vote of sampled-weight argmax classes
 agg_softmax - argmax of mean sampled softmax vectors
 init_std    - sample with original initial sigma, average draw accuracies

Crucially test_mc is NOT the same decision rule as agg_softmax.
The main project's posterior_predict remains unchanged. This module
produces a separately labeled evaluator-only source-alignment audit.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import RunConfig
from .data import load_mnist, build_eval_sets
from .experiments import validate_run
from .upstream_adapter import OriginalBGDAdapter, construct_reference_mlp
from .provenance import source_fingerprint
from .trace_integrity import file_record


HISTORICAL_METHODS=("map","test_mc","committee","agg_softmax","init_std")


@torch.no_grad()
def historical_batch_scores(
    model: torch.nn.Module,optimizer: OriginalBGDAdapter,
    images: torch.Tensor, labels: torch.Tensor,
    generator: torch.Generator, *, mode: str,
    mc_samples: int,committee_size: int,
) -> dict:
    """Return original-author accuracy/CE semantics, with no hidden task mask."""
    if mode not in HISTORICAL_METHODS:
        raise ValueError("Unsupported pinned original inference rule")
    if (type(mc_samples) is not int or mc_samples<1 or
            type(committee_size) is not int or committee_size<1):
        raise ValueError("MC and committee sizes must be positive integers")
    if labels.ndim!=1 or len(labels)!=len(images) or not len(labels):
        raise ValueError("Historical evaluator requires aligned nonempty batch")
    draw_count=(1 if mode=="map" else
                committee_size if mode=="committee" else mc_samples)
    probabilities=None
    votes=None
    average_accuracy=0.
    average_cross_entropy=0.
    try:
        for _ in range(draw_count):
            if mode=="map":
                optimizer.set_to_mean()
            elif mode=="init_std":
                # Pinned NNTrainer.randomize_weights(force_std=std_init):
                # ignore current posterior scale without altering its state.
                for name,parameter in optimizer.parameters:
                    noise=torch.randn(parameter.shape,device=parameter.device,
                        dtype=parameter.dtype,generator=generator)
                    parameter.copy_(optimizer.mean[name]+optimizer.cfg.std_init*noise)
            else:
                optimizer.sample_into_model(generator)
            logits=model(images)
            if logits.ndim!=2 or logits.shape[0]!=len(labels):
                raise ValueError("Invalid original-model prediction dimensions")
            p=F.softmax(logits,dim=1)
            predictions=p.argmax(dim=1)
            average_accuracy+=float((predictions==labels).float().mean())/draw_count
            average_cross_entropy+=float(F.cross_entropy(
                logits,labels,reduction="mean"))/draw_count
            if mode=="committee":
                if votes is None:
                    votes=torch.zeros_like(p,dtype=torch.int64)
                votes.scatter_add_(1,predictions[:,None],
                                   torch.ones_like(predictions[:,None],dtype=torch.int64))
            elif mode=="agg_softmax":
                probabilities=p/draw_count if probabilities is None else (
                    probabilities+p/draw_count)
        if mode=="committee":
            final= votes.argmax(dim=1)
            accuracy=float((final==labels).float().mean())
        elif mode=="agg_softmax":
            final=probabilities.argmax(dim=1)
            accuracy=float((final==labels).float().mean())
        else:
            accuracy=average_accuracy
        return {
            "mode":mode,
            "accuracy_fraction":accuracy,
            "average_individual_draw_accuracy":average_accuracy,
            "mean_draw_cross_entropy":average_cross_entropy,
            "weight_sample_forwards":draw_count,
            "decision_rule":{
                "map":"posterior_mean_argmax",
                "test_mc":"mean_accuracy_over_individual_draws",
                "committee":"majority_vote_of_draw_argmax",
                "agg_softmax":"argmax_of_mean_softmax",
                "init_std":"mean_accuracy_over_original_std_draws",
            }[mode],
        }
    finally:
        optimizer.set_to_mean()


@torch.no_grad()
def historical_eval_modes(
    model,optimizer,eval_sets,*,device:torch.device,
    seed:int,mc_samples:int=10,committee_size:int=10,
    modes:tuple[str,...]=HISTORICAL_METHODS,
    batch_size:int=256,
) -> dict:
    if (not modes or len(set(modes))!=len(modes) or
            any(m not in HISTORICAL_METHODS for m in modes)):
        raise ValueError("Historical inference modes must be declared and distinct")
    if (type(batch_size) is not int or batch_size<1 or
            type(seed) is not int or seed<0):
        raise ValueError("Historical evaluator requires valid batch size and RNG seed")
    if not eval_sets:
        raise ValueError("Historical evaluator has no held-out domains")
    original_train=model.training
    model.eval()
    results={}
    try:
        # Separate, reproducible generators avoid mode-order side effects.
        # Modes sharing posterior sigma use the same seed and draw sequence;
        # MAP needs no draw and init_std only changes draw scale.
        for mode in modes:
            generator=torch.Generator(device=device).manual_seed(seed+770001)
            totals=[]
            for domain,(images,labels) in enumerate(eval_sets):
                if not len(labels):
                    raise ValueError("A historical evaluation source is empty")
                correct_fraction=0.
                mean_ce=0.
                forwards=0
                for offset in range(0,len(labels),batch_size):
                    x=images[offset:offset+batch_size].to(device)
                    y=labels[offset:offset+batch_size].to(device)
                    metrics=historical_batch_scores(model,optimizer,x,y,
                        generator,mode=mode,
                        mc_samples=mc_samples,committee_size=committee_size)
                    n=len(y)
                    correct_fraction+=metrics["accuracy_fraction"]*n
                    mean_ce+=metrics["mean_draw_cross_entropy"]*n
                    forwards+=metrics["weight_sample_forwards"]
                totals.append({
                    "domain_index":domain,
                    "examples":len(labels),
                    "accuracy_fraction":correct_fraction/len(labels),
                    "mean_draw_cross_entropy":mean_ce/len(labels),
                    "weight_sample_forwards":forwards,
                })
            examples=sum(x["examples"] for x in totals)
            results[mode]={
                "mode":mode,
                "domain_results":totals,
                "mean_domain_accuracy":sum(
                    x["accuracy_fraction"] for x in totals)/len(totals),
                "sample_weighted_accuracy":sum(
                    x["accuracy_fraction"]*x["examples"] for x in totals)/examples,
                "sample_weighted_draw_cross_entropy":sum(
                    x["mean_draw_cross_entropy"]*x["examples"] for x in totals)/examples,
                "weight_sample_forwards":sum(
                    x["weight_sample_forwards"] for x in totals),
            }
    finally:
        optimizer.set_to_mean()
        model.train(original_train)
    return {
        "schema":"drift-bgd-historical-inference-v1",
        "inference_rules":list(modes),"mc_samples":mc_samples,
        "committee_size":committee_size,"seed":seed,
        "results":results,
        "historical_accuracy_units":"fraction_0_to_1_not_percent",
        "source_semantics":(
            "Per-draw loss and accuracy for test_mc/init_std; committee "
            "majority class and agg_softmax probability-average decisions"),
        "comparison_caveat":(
            "Source-aligned inference rules on a modern source-backed "
            "checkpoint, NOT a bitwise replay of 2019 RNG/loader"),
    }


def audit_completed_original_inference(
    run_dir:str|Path, *,data_root:str|Path="data",
    output:str|Path,device:str="cpu",
    modes:tuple[str,...]=HISTORICAL_METHODS,
    mc_samples:int=10,committee_size:int=10,
    batch_size:int=256,
) -> dict:
    """Independently evaluate five historical rules on a validated checkpoint."""
    root=Path(run_dir)
    valid=validate_run(root)
    if not valid.get("valid"):
        raise ValueError("Historical inference requires independently valid completed run")
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    if (cfg.bgd.optimizer!="bgd" or cfg.bgd.backend!="original" or
            cfg.model.source_architecture!="original" or
            cfg.stream.scenario!="paper_profile" or cfg.stream.name!="permuted"):
        raise ValueError("Historical five-rule audit requires pinned original paper-profile BGD")
    if device not in {"cpu","cuda"}:
        raise ValueError("Explicit cpu/cuda required for source inference comparison")
    if device=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA explicitly requested but unavailable")
    destination=torch.device(device)
    model=construct_reference_mlp(cfg.model).to(destination)
    opt=OriginalBGDAdapter(model,cfg.bgd)
    checkpoint=root/"training_checkpoint.pt"
    state=torch.load(checkpoint,map_location=destination,weights_only=False)
    if state.get("config_digest")!=cfg.digest():
        raise ValueError("Historical inference checkpoint configuration mismatch")
    opt.load_state_dict(state["optimizer"])
    eval_split=manifest["evaluation_split"]
    if eval_split!="test":
        # A historical 60k-train, 10k-test protocol has no validation set.
        raise ValueError("Full original-paper comparison must use official test split")
    _,validation,test=load_mnist(cfg.stream,data_root,download=False)
    eval_sets=build_eval_sets(cfg.stream,test)
    report=historical_eval_modes(
        model,opt,eval_sets,device=destination,seed=cfg.seed,
        mc_samples=mc_samples,committee_size=committee_size,
        modes=modes,batch_size=batch_size)
    report.update({
        "run_dir":str(root.resolve()),
        "run_config_digest":cfg.digest(),
        "code_fingerprint":source_fingerprint(),
        "checkpoint_record":file_record(checkpoint),
        "dataset_fingerprints":manifest["dataset_fingerprints"],
        "evaluation_split":eval_split,
        "training_performed":False,
        "heldout_used_for_tuning":False,
    })
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as handle:
        handle.write(json.dumps(report,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return report
