"""Independent stationary-domain reference targets for censored adaptation time.

This is an EXTERNAL EVALUATOR operation, not part of a task-agnostic learner.
It trains one fresh source-only model per generating domain, and freezes
validation-derived performance targets before test-time evaluation.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
from .config import RunConfig
from .training import train_run
from .experiments import validate_run


def protocol_keys(cfg: RunConfig) -> dict:
    stream = cfg.stream
    return {
        "data_name": stream.name,
        "num_domains": stream.num_domains,
        "batch_size": stream.batch_size,
        "severity": stream.severity,
        "transformation_seed": stream.transformation_seed,
        "validation_size": stream.validation_size,
        "max_eval_examples": stream.max_eval_examples,
        "architecture": cfg.model.__dict__,
    }


def run_stationary_targets(base: RunConfig, *,
                           output: str | Path,
                           reference_steps: int = 4000,
                           data_root: str = "data",
                           evaluation_split: str = "validation") -> dict:
    base.validate()
    if evaluation_split != "validation":
        raise ValueError("Stationary target calibration MUST use validation, not test")
    if reference_steps < 1:
        raise ValueError("reference_steps must be positive")
    root = Path(output)
    root.parent.mkdir(parents=True, exist_ok=True)
    targets = {}
    references = []
    for domain in range(base.stream.num_domains):
        stream_cfg = replace(
            base.stream, scenario="stationary", total_steps=reference_steps,
            transition_steps=0, stationary_domain=domain)
        diffusion_cfg = replace(base.diffusion, mode="none")
        run_cfg = replace(
            base, stream=stream_cfg, diffusion=diffusion_cfg,
            output_dir=str(root.parent/(root.stem+"_reference_runs")/f"domain_{domain}"),
        )
        run_cfg.validate()
        job_dir = Path(run_cfg.output_dir)
        if job_dir.exists() and (job_dir/"training_checkpoint.pt").exists():
            valid = validate_run(job_dir)
            if not valid["valid"]:
                train_run(run_cfg, data_root=data_root,
                          eval_split="validation", resume=True)
        else:
            train_run(run_cfg, data_root=data_root, eval_split="validation")
        valid = validate_run(job_dir)
        if not valid["valid"]:
            raise RuntimeError(f"Stationary reference domain {domain} failed: {valid}")
        rows = [json.loads(s) for s in (job_dir/"evaluations.jsonl").read_text().splitlines()
                if s.strip()]
        if rows[-1]["step"] != reference_steps:
            raise RuntimeError("Reference stopped before target evaluation")
        targets[str(domain)] = float(rows[-1]["accuracies"][domain])
        references.append({"domain":domain,"config_digest":run_cfg.digest(),
                           "run_directory":str(job_dir),
                           "validation_accuracy":targets[str(domain)]})
    report = {
        "target_type":"independent_stationary_reference",
        "split":"validation",
        "reference_optimizer":base.bgd.optimizer,
        "reference_steps":reference_steps,
        "protocol":protocol_keys(base),
        "targets":targets,
        "references":references,
        "warning":"Evaluator-only threshold; never supplied to online adaptation",
    }
    root.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report


def load_adaptation_targets(path: str | Path, cfg: RunConfig) -> dict[int,float]:
    report = json.loads(Path(path).read_text())
    if report.get("target_type") != "independent_stationary_reference":
        raise ValueError("Adaptation thresholds must originate from independent references")
    if report.get("split") != "validation":
        raise ValueError("Only validation-derived adaptation thresholds may be loaded")
    if report.get("protocol") != protocol_keys(cfg):
        raise ValueError("Domain or transform protocol mismatch in adaptation targets")
    targets = {int(k):float(v) for k,v in report["targets"].items()}
    if set(targets) != set(range(cfg.stream.num_domains)):
        raise ValueError("Missing/extra target domain")
    if any(not 0 <= v <= 1 for v in targets.values()):
        raise ValueError("Invalid reference accuracy")
    return targets
