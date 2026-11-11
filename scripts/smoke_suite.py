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
                 optimizer: str = "bgd") -> RunConfig:
    base = RunConfig()
    name = "synthetic_rotation" if scenario == "trajectory" else "synthetic"
    stream = replace(base.stream, name=name, scenario=scenario, num_domains=2,
                     total_steps=16, transition_steps=2, batch_size=8,
                     validation_size=0, max_eval_examples=16,
                     switch_count=3, pulse_steps=2)
    bgd = replace(base.bgd, optimizer=optimizer, mc_samples=1,
                  prediction_samples=1, point_lr=0.003)
    detector = replace(base.detector, warmup_steps=3)
    diffusion = replace(base.diffusion, mode=method)
    return replace(base, stream=stream, bgd=bgd, detector=detector,
                   diffusion=diffusion, output_dir=str(root),
                   device="cpu", evaluation_interval=4,
                   checkpoint_interval=4)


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
    results = []
    for label, scenario, method, optimizer in cases:
        cfg = small_config(root/label,scenario,method,optimizer)
        path=Path(cfg.output_dir)
        if (path/"summary.json").exists():
            verdict = validate_run(path)
            if verdict["valid"] and verdict.get("source_code_matches_current", False):
                results.append({"case":label,"status":"reused"})
                continue
            raise RuntimeError(
                f"Refusing stale or invalid synthetic result {path}: {verdict}. "
                "Use a fresh output prefix for a new source revision."
            )
        if path.exists() and (path/"training_checkpoint.pt").exists():
            summary=train_run(cfg,resume=True)
        else:
            summary=train_run(cfg)
        audit=validate_run(path)
        if summary["status"] != "completed" or not audit["valid"]:
            raise RuntimeError(f"Integration case {label} failed scientific audit: {audit}")
        results.append({"case":label,"status":"valid",
                        "prequential_accuracy":summary["mean_prequential_accuracy"]})
    report={"status":"passed","cases":len(results),"results":results,
            "note":"Tiny synthetic integration tests only; not real-data evidence"}
    (root/"smoke_suite_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
