"""Executable CPU synthetic integration suite across methods and drift scenarios.

Usage: python scripts/smoke_suite.py --output results/integration_smoke
This performs REAL (tiny) training, scoring and checkpoint writes, not only
static imports. It never claims MNIST or GPU scientific validation.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run

METHODS = ("none", "constant", "uniform", "selective", "rate_selective")
SCENARIOS = ("balanced", "stationary", "stationary_chunks", "recurrence", "pulse",
             "rapid_switch", "trajectory", "paper_profile")


def small_config(root: Path, scenario: str, method: str,
                 optimizer: str = "bgd", *, backend: str = "independent",
                 proposal: bool = False) -> RunConfig:
    base = RunConfig()
    name = "synthetic_rotation" if scenario == "trajectory" else "synthetic"
    stream = replace(base.stream, name=name, scenario=scenario, num_domains=2,
                     total_steps=16, transition_steps=2, batch_size=8,
                     validation_size=0, max_eval_examples=16,
                     switch_count=3, pulse_steps=2)
    bgd = replace(base.bgd, optimizer=optimizer, backend=backend,
                  mc_samples=1, prediction_samples=1, point_lr=0.003)
    detector = replace(base.detector, warmup_steps=3)
    model = base.model
    if backend == "original":
        model = replace(model, source_architecture="original",
                        initialization="legacy_xavier")
    if proposal:
        # This deliberately fixed synthetic calibration is for engineering
        # smoke testing ONLY, never a scientific detector-calibration artifact.
        calibration = {name: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
                       for name in ("surprise", "kl", "conflict")}
        detector = replace(detector, mode="proposal_cusum", enabled=True,
                           calibration=calibration)
    diffusion = replace(base.diffusion, mode=method)
    cfg = replace(base, stream=stream, bgd=bgd, model=model,
                  detector=detector, diffusion=diffusion,
                  output_dir=str(root), device="cpu",
                  evaluation_interval=4, checkpoint_interval=4)
    cfg.validate()
    return cfg




def valid_existing_smoke_or_fail(cfg: RunConfig) -> bool:
    """Reuse only an exact matching, current-source, scientifically valid run."""
    output=Path(cfg.output_dir)
    summary=output/"summary.json"
    if not summary.exists():
        return False
    manifest=json.loads((output/"manifest.json").read_text())
    if manifest.get("config_digest") != cfg.digest():
        raise RuntimeError(
            "Smoke directory contains a result for a DIFFERENT configuration; "
            "do not silently reuse valid-but-wrong scientific outcomes")
    verdict=validate_run(output)
    if not verdict["valid"] or not verdict.get("source_code_matches_current",False):
        raise RuntimeError(
            f"Refusing stale or invalid synthetic result {output}: {verdict}")
    return True

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/integration_smoke")
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    cases = [(f"bgd_{m}","balanced",m,"bgd") for m in METHODS]
    cases += [(f"point_{opt}","balanced","none",opt)
              for opt in ("sgd","adam")]
    cases += [(f"scenario_{scenario}",scenario,"selective","bgd")
              for scenario in SCENARIOS if scenario != "balanced"]
    # Original authors' update, original FC2Layers model, original Xavier
    # initialization, plus every proposal policy through the causal CUSUM.
    original_cases = [
        ("original_source_bgd", "balanced", "none", False),
        ("original_source_paper_profile", "paper_profile", "none", False),
        ("proposal_original_constant", "balanced", "proposal_constant", True),
        ("proposal_original_global", "balanced", "proposal_global", True),
        ("proposal_original_selective", "balanced", "proposal_selective", True),
    ]
    results = []
    for label, scenario, method, optimizer in cases:
        cfg = small_config(root/label,scenario,method,optimizer)
        path=Path(cfg.output_dir)
        if valid_existing_smoke_or_fail(cfg):
            results.append({"case":label,"status":"reused"})
            continue
        if path.exists() and (path/"training_checkpoint.pt").exists():
            summary=train_run(cfg,resume=True)
        else:
            summary=train_run(cfg)
        audit=validate_run(path)
        if summary["status"] != "completed" or not audit["valid"]:
            raise RuntimeError(f"Integration case {label} failed scientific audit: {audit}")
        results.append({"case":label,"status":"valid",
                        "prequential_accuracy":summary["mean_prequential_accuracy"]})
    for label, scenario, method, is_proposal in original_cases:
        cfg = small_config(root/label, scenario, method,
                           backend="original", proposal=is_proposal)
        path = Path(cfg.output_dir)
        if valid_existing_smoke_or_fail(cfg):
            results.append({"case":label,"status":"reused"})
            continue
        if path.exists() and (path/"training_checkpoint.pt").exists():
            summary = train_run(cfg, resume=True)
        else:
            summary = train_run(cfg)
        audit = validate_run(path)
        if summary["status"] != "completed" or not audit["valid"]:
            raise RuntimeError(f"Source-original case {label} failed: {audit}")
        assert summary["bgd_backend"] == "original"
        assert summary["model_source"] == "original"
        assert summary["model_initialization"] == "legacy_xavier"
        results.append({"case": label, "status": "valid",
                        "prequential_accuracy": summary["mean_prequential_accuracy"]})
    report={"status":"passed","cases":len(results),"results":results,
            "note":"Includes original-source BGD and VG-BGD; tiny synthetic integration only, not scientific evidence"}
    (root/"smoke_suite_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
