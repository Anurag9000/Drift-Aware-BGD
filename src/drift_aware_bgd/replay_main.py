"""Independently replay the final held-out evaluator from a BGD-run checkpoint.

This does not train or change any saved artifact. A replay requires the exact
dataset bytes, source fingerprint, original evaluation split, posterior state,
and the saved RNG state from BEFORE the final MC evaluation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .config import RunConfig
from .data import load_mnist, load_cifar10, make_synthetic, build_eval_sets
from .data_integrity import dataset_fingerprints
from .gaussian_benchmark import load_gaussian
from .models import MNISTMLP, CIFARSmallCNN
from .foo_vb_matrix import MatrixFOOVB
from .optim import DiagonalBGD
from .upstream_adapter import OriginalBGDAdapter, construct_reference_mlp
from .point import PointOptimizer
from .provenance import source_fingerprint
from .training import evaluate_all


def _dataset(cfg, root: str, download: bool):
    name = cfg.stream.name
    if name in {"synthetic", "synthetic_rotation"}:
        return make_synthetic(cfg.stream)
    if name == "gaussian":
        return load_gaussian(cfg.stream)
    if name == "cifar10":
        return load_cifar10(cfg.stream, root, download=download)
    return load_mnist(cfg.stream, root, download=download)


def _model_optimizer(cfg: RunConfig, device: torch.device):
    if cfg.model.source_architecture == "original":
        model = construct_reference_mlp(cfg.model)
    elif cfg.model.backbone == "small_cnn":
        model = CIFARSmallCNN(cfg.model)
    else:
        model = MNISTMLP(cfg.model)
    # Same precision and diagnostic optimizer class as train_run.
    model = model.to(device=device, dtype=(torch.float64 if
                     cfg.bgd.track_b_precision == "float64" else torch.float32))
    if cfg.bgd.optimizer == "bgd":
        opt_type = OriginalBGDAdapter if cfg.bgd.backend == "original" else DiagonalBGD
        if cfg.bgd.track_b_variant != "standard":
            from .track_b_mechanisms import TrackBDiagnosticBGD
            opt_type = TrackBDiagnosticBGD
        optimizer = opt_type(model, cfg.bgd)
    elif cfg.bgd.optimizer == "foo_vb":
        optimizer = MatrixFOOVB(
            model, mc_samples=cfg.bgd.mc_samples,
            alpha=cfg.bgd.foo_alpha, eta=cfg.bgd.foo_eta)
    else:
        optimizer = PointOptimizer(model, cfg.bgd)
    return model, optimizer


def replay_final_evaluation(path: str | Path, *, data_root: str = "data",
                            download: bool = False,
                            atol: float = 1e-6) -> dict:
    """Return a comparison report; no saved evaluation fields are trusted.

    Device is intentionally NOT freely overrideable: different numerical
    backends may fail strict parity despite valid statistical performance.
    """
    path = Path(path)
    manifest=json.loads((path/"manifest.json").read_text())
    summary=json.loads((path/"summary.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    if manifest["config_digest"]!=cfg.digest():
        raise ValueError("Manifest configuration identity mismatch")
    if manifest.get("code_fingerprint")!=source_fingerprint():
        raise ValueError("Replay source revision differs from the training source")
    if summary.get("status")!="completed" or manifest.get("status")!="completed":
        raise ValueError("Replay requires completed training")
    if manifest.get("evaluation_split") not in {"validation","test"}:
        raise ValueError("Unknown original evaluation split")
    if not math.isfinite(float(atol)) or atol<0:
        raise ValueError("Replay absolute tolerance must be finite and nonnegative")
    device=torch.device(summary["device"])
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Original CUDA evaluation cannot be replayed on this CPU-only host")
    checkpoint=torch.load(path/"training_checkpoint.pt",
                          map_location=device,weights_only=False)
    if (checkpoint.get("config_digest")!=cfg.digest() or
            checkpoint.get("code_fingerprint")!=source_fingerprint()):
        raise ValueError("Checkpoint revision/configuration mismatch")
    if checkpoint.get("stream",{}).get("cursor")!=cfg.stream.total_steps:
        raise ValueError("Replay requires a complete final checkpoint")
    rng_before=checkpoint.get("final_eval_rng_start")
    if not isinstance(rng_before,torch.Tensor):
        raise ValueError("Final evaluation pre-sampling RNG state was not saved")
    source=_dataset(cfg,data_root,download=download)
    fingerprints=dataset_fingerprints(*source)
    if (fingerprints!=checkpoint.get("dataset_fingerprints") or
            fingerprints!=manifest.get("dataset_fingerprints") or
            fingerprints!=summary.get("dataset_fingerprints")):
        raise ValueError("Exact dataset bytes do not match the saved run")
    original_rows=[json.loads(line) for line in
                   (path/"evaluations.jsonl").read_text().splitlines() if line.strip()]
    final=[row for row in original_rows if row["step"]==cfg.stream.total_steps]
    if len(final)!=1:
        raise ValueError("Missing or duplicated final evaluator snapshot")
    eval_data=source[1] if manifest["evaluation_split"]=="validation" else source[2]
    eval_sets=build_eval_sets(cfg.stream,eval_data)
    model,opt=_model_optimizer(cfg,device)
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["optimizer"])
    rng=torch.Generator(device=device)
    rng.set_state(rng_before.to("cpu"))
    rebuilt=evaluate_all(model,opt,eval_sets,rng,
                         cfg.bgd.prediction_samples,device)
    problems=[]
    for field in ("accuracies","nlls","eces","briers"):
        recorded=final[0].get(field)
        computed=rebuilt[field]
        if (not isinstance(recorded,list) or len(recorded)!=len(computed) or
                any(not isinstance(x,(int,float)) or not math.isfinite(x) or
                    abs(x-y)>atol for x,y in zip(recorded,computed))):
            problems.append(f"Final heldout {field} cannot be reproduced")
    return {"valid":not problems,"problems":problems,
            "run":str(path),"step":cfg.stream.total_steps,
            "evaluation_split":manifest["evaluation_split"],
            "resolved_device":str(device),"absolute_tolerance":atol,
            "recorded":{k:final[0].get(k) for k in rebuilt},
            "replayed":rebuilt}
