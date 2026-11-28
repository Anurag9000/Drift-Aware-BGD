"""Track B evaluator-only artifact collection and checkpoint interventions.

This module never changes a training artifact or exposes old-domain gradients
to an online learner. Only validated final checkpoints are loaded.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .config import RunConfig
from .experiments import validate_run
from .metrics import expected_calibration_error
from .data import build_eval_sets,load_mnist,load_cifar10,make_synthetic
from .gaussian_benchmark import load_gaussian
from .data_integrity import dataset_fingerprints
from .models import MNISTMLP,CIFARSmallCNN
from .upstream_adapter import OriginalBGDAdapter,construct_reference_mlp
from .optim import DiagonalBGD
from .track_b_mechanisms import TrackBDiagnosticBGD
from .trace_integrity import file_record


def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def hash_file(path):return file_record(Path(path))["sha256"]


def collect_run(job,root):
    root=Path(root)
    if job["runner"]=="vbs":
        from .vbs_experiment import validate_vbs_experiment,VBSRunConfig
        audit=validate_vbs_experiment(root)
        if not audit.get("valid"):raise ValueError("VBS artifact is not valid")
        manifest=read(root/"vbs_manifest.json")
        summary=read(root/"vbs_summary.json")
        return {"job_id":job["job_id"],"runner":"vbs","manifest":manifest,"summary":summary,
                "audit":audit,"summary_sha256":hash_file(root/"vbs_summary.json")}
    audit=validate_run(root)
    if not audit.get("valid"):raise ValueError("Cannot collect invalid BGD run: "+str(audit.get("problems")))
    manifest=read(root/"manifest.json");summary=read(root/"summary.json")
    cfg=RunConfig.from_dict(manifest["config"])
    result={"job_id":job["job_id"],"runner":"bgd","manifest":manifest,"summary":summary,
            "audit":audit,"summary_sha256":hash_file(root/"summary.json"),
            "evaluations":lines(root/"evaluations.jsonl")}
    # Preserve full immutable traces on host; transfer compact causal evidence
    # and exact original trace hash. No model/checkpoint/data transfer needed.
    prediction=lines(root/"prequential.jsonl")
    result["posterior_trajectory"]=[{"step":r["step"],"posterior":r["posterior"]}
                                  for r in prediction if "posterior" in r]
    if job.get("cohort_role") in {"normalizer_fit","threshold_fit","stationary_audit","drift_audit"} or job["block"] in {"B06","B12","B13"}:
        keys=("step","prequential_nll","lagged_posterior_kl","lagged_gradient_conflict",
              "prequential_accuracy","prequential_brier")
        result["signals"]=[{k:r.get(k) for k in keys} for r in prediction]
        result["signal_trace_sha256"]=hash_file(root/"prequential.jsonl")
        truth=lines(root/"environment_truth.jsonl")
        result["environment"]=[{k:r.get(k) for k in ("step","true_drift_rate_proxy",
                "truth_measure","gaussian_population_joint_tv_rate","track_b_corrupted_labels",
                "source_domain_counts","phase","transition_index","mixture_weight")}
                               for r in truth]
        result["environment_sha256"]=hash_file(root/"environment_truth.jsonl")
    if job["block"] in {"B11","B15"}:
        result["training_update_statistics"]=[{k:r.get(k) for k in ("step","track_b_update_l2",
              "track_b_mean_gradient_l2","track_b_sgd_lr_proxy")} for r in prediction]
    return result


def load_model(root,data_root):
    root=Path(root)
    audit=validate_run(root)
    if not audit.get("valid"):raise ValueError("Checkpoint audit failed")
    m=read(root/"manifest.json");cfg=RunConfig.from_dict(m["config"])
    if cfg.bgd.optimizer!="bgd":
        raise ValueError("Diagonal BGD posterior probe only")
    dataset=(make_synthetic(cfg.stream) if cfg.stream.name in {"synthetic","synthetic_rotation"}
             else load_gaussian(cfg.stream) if cfg.stream.name=="gaussian"
             else load_cifar10(cfg.stream,data_root,download=False) if cfg.stream.name=="cifar10"
             else load_mnist(cfg.stream,data_root,download=False))
    if dataset_fingerprints(*dataset)!=m["dataset_fingerprints"]:
        raise ValueError("Evaluator data identity differs from checkpoint")
    model=(construct_reference_mlp(cfg.model) if cfg.model.source_architecture=="original"
           else CIFARSmallCNN(cfg.model) if cfg.model.backbone=="small_cnn" else MNISTMLP(cfg.model))
    dtype=torch.float64 if cfg.bgd.track_b_precision=="float64" else torch.float32
    model=model.to(dtype=dtype,device="cpu")
    ctor=(TrackBDiagnosticBGD if cfg.bgd.track_b_variant!="standard" else
          OriginalBGDAdapter if cfg.bgd.backend=="original" else DiagonalBGD)
    opt=ctor(model,cfg.bgd)
    ckpt=root/"training_checkpoint.pt"
    if file_record(ckpt)!=m["completed_checkpoint_record"]:
        raise ValueError("Checkpoint byte identity changed")
    # This is a locally produced, trusted, independently attested checkpoint,
    # not an arbitrary downloaded pickle.
    state=torch.load(ckpt,map_location="cpu",weights_only=False)
    if state.get("config_digest")!=cfg.digest() or state.get("dataset_fingerprints")!=m["dataset_fingerprints"]:
        raise ValueError("Checkpoint configuration/data identity mismatch")
    model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    opt.set_to_mean();model.eval()
    sets=build_eval_sets(cfg.stream,dataset[1 if m["evaluation_split"]=="validation" else 2],max_items=256)
    return cfg,m,model,opt,sets,read(root/"summary.json")


def grad(model,images,labels):
    model.zero_grad(set_to_none=True)
    x=images.to(dtype=next(model.parameters()).dtype)
    loss=F.cross_entropy(model(x),labels)
    loss.backward()
    return {n:p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for n,p in model.named_parameters() if p.requires_grad}


def cosine(a,b):
    aa=torch.cat([a[k].flatten().double() for k in a]);bb=torch.cat([b[k].flatten().double() for k in a])
    n=float(aa.norm()*bb.norm())
    return float((aa@bb)/n) if n>0 else None


@torch.no_grad()
def loss_at(model,images,labels):
    return float(F.cross_entropy(model(images.to(dtype=next(model.parameters()).dtype)),labels))


@torch.no_grad()
def predictive_probe(model,opt,sets,seed):
    rows=[]
    for mode in ("mean",1,5,10,20,50):
        rng=torch.Generator().manual_seed(seed+481)
        for j,(images,labels) in enumerate(sets):
            x=images.to(dtype=next(model.parameters()).dtype)
            if mode=="mean":
                opt.set_to_mean();probs=F.softmax(model(x),1);entropy_draw=-(probs*probs.clamp_min(1e-12).log()).sum(1)
            else:
                draws=[]
                for _ in range(mode):
                    opt.sample_into_model(rng);draws.append(F.softmax(model(x),1))
                samples=torch.stack(draws)
                probs=samples.mean(0)
                entropy_draw=-(samples*samples.clamp_min(1e-12).log()).sum(2).mean(0)
            entropy=-(probs*probs.clamp_min(1e-12).log()).sum(1)
            rows.append({"mode":mode,"domain":j,"examples":len(labels),
                "accuracy":float((probs.argmax(1)==labels).float().mean()),
                "nll":float(-probs.gather(1,labels[:,None]).clamp_min(1e-12).log().mean()),
                "brier":float((probs-F.one_hot(labels,10)).square().sum(1).mean()),
                "ece":float(expected_calibration_error(probs,labels)),
                "entropy":float(entropy.mean()),"mutual_information_proxy":float((entropy-entropy_draw).clamp_min(0).mean()),
                "forwards":1 if mode=="mean" else mode})
    opt.set_to_mean()
    return rows


def checkpoint_probe(root,data_root="data"):
    cfg,m,model,opt,sets,summary=load_model(root,data_root)
    current=summary["retention"].get("latest_acquired_domain")
    hist=summary["retention"].get("historical_domain_ids",[])
    prior=hist[0] if hist else None
    report={"schema":"track-b-evaluator-checkpoint-v1","config_digest":cfg.digest(),
            "checkpoint_record":m["completed_checkpoint_record"],"dataset_fingerprints":m["dataset_fingerprints"],
            "scope":"Final checkpoint, fixed <=256 evaluator examples per domain, no training or tuning",
            "evaluation_split":m["evaluation_split"],"predictive":predictive_probe(model,opt,sets,cfg.seed),
            "historical_domain":prior,"current_domain":current,"parameter_perturbations":[],"gradient_interference":None}
    if prior is None or current is None:return report
    params=dict(model.named_parameters());base={n:p.detach().clone() for n,p in params.items()}
    old_x,old_y=sets[prior];new_x,new_y=sets[current]
    try:
        old=grad(model,old_x,old_y);new=grad(model,new_x,new_y)
        scaled={n:opt.std[n].square()*v for n,v in new.items()}
        old_loss=loss_at(model,old_x,old_y);new_loss=loss_at(model,new_x,new_y)
        report["gradient_interference"]={"cos_raw":cosine(old,new),"cos_scaled":cosine(old,scaled),
                                         "historical_loss_before":old_loss,"current_loss_before":new_loss,"directions":[]}
        for name,direction in (("raw",new),("variance_scaled",scaled)):
            norm=math.sqrt(sum(float(v.double().square().sum()) for v in direction.values()))
            if norm==0:continue
            with torch.no_grad():
                for n,p in params.items():p.copy_(base[n]-direction[n]*(.01/norm))
            report["gradient_interference"]["directions"].append({"direction":name,"update_l2":.01,
                "historical_loss_delta":loss_at(model,old_x,old_y)-old_loss,
                "current_loss_delta":loss_at(model,new_x,new_y)-new_loss})
            with torch.no_grad():
                for n,p in params.items():p.copy_(base[n])
        rng=torch.Generator().manual_seed(cfg.seed+887)
        for n,p in params.items():
            var=opt.std[n].flatten().square()
            if var.numel()<5:continue
            order=torch.argsort(var,stable=True);size=var.numel()//5
            for q in range(5):
                inds=order[q*size:(q+1)*size]
                for scale in (.001,.01):
                    for trial in range(2):
                        sign=torch.randint(0,2,(size,),generator=rng).to(p.dtype)*2-1
                        amplitude=scale*max(1.,float(base[n].norm()))
                        delta=sign*(amplitude/math.sqrt(size))
                        with torch.no_grad():
                            p.copy_(base[n]);flat=p.reshape(-1)
                            flat[inds]+=delta
                        report["parameter_perturbations"].append({"parameter":n,"variance_quantile":q,
                            "count":size,"variance_mean":float(var[inds].mean()),
                            "historical_squared_gradient_mean":float(old[n].flatten()[inds].square().mean()),
                            "trial":trial,"perturbation_l2":amplitude,
                            "historical_loss_delta":loss_at(model,old_x,old_y)-old_loss,
                            "current_loss_delta":loss_at(model,new_x,new_y)-new_loss})
                        with torch.no_grad():p.copy_(base[n])
    finally:
        with torch.no_grad():
            for n,p in params.items():p.copy_(base[n])
        model.zero_grad(set_to_none=True);opt.set_to_mean()
    return report
