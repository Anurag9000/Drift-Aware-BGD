#!/usr/bin/env python3
"""Validation-only global-variance strength to match selective injected Q.

Fit an analytic full-trace *open-loop* global-Q strength against the observed
selective validation trajectory; then demand a separate *closed-loop*
independent validation audit before permitting any scientific treatment.
No science/test outcomes are available or read by this calibrator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import math

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.provenance import source_fingerprint


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def solve_global_strength(volatility: list[float], target: float,
                          base: float, cap: float) -> tuple[float, float]:
    """Return (positive strength, predicted cumulative mean-per-parameter Q).

    The monotone bisection is exact in the frozen open-loop volatility trace
    but needs a separate independent *closed-loop* validation audit.
    """
    if (not volatility or target <= 0 or base <= 0 or cap <= 0 or
            not all(math.isfinite(x) and 0 <= x <= 1 for x in volatility)):
        raise ValueError("Invalid global-Q fitting problem")
    def predicted(strength):
        return sum(base*min(cap, strength*x) for x in volatility)
    upper = 1e-8
    while predicted(upper) < target:
        upper *= 2
        if upper > 10:
            raise ValueError("No reachable global Q strength")
    lower = 0.0
    for _ in range(65):
        middle = (lower+upper)/2
        if predicted(middle) < target:
            lower = middle
        else:
            upper = middle
    selected = (lower+upper)/2
    reached = predicted(selected)
    if abs(reached/target-1)>1e-7:
        raise ValueError("Global Q numerical matching failed")
    return selected, reached


def fit(reference: Path, rate: int):
    check = validate_run(reference)
    if not check.get("valid") or not check.get("source_code_matches_current"):
        raise ValueError("Source-matched independent validation of reference failed")
    manifest = json.loads((reference/"manifest.json").read_text())
    summary = json.loads((reference/"summary.json").read_text())
    cfg = RunConfig.from_dict(manifest["config"])
    if (manifest.get("evaluation_split") != "validation" or
            cfg.diffusion.mode != "proposal_selective" or
            cfg.stream.scenario != "balanced" or
            cfg.stream.transition_steps != rate or
            cfg.stream.batch_size != 512 or
            cfg.bgd.gradient_reduction != "sum" or
            cfg.bgd.optimizer != "bgd" or
            cfg.bgd.backend != "original" or
            cfg.detector.mode != "proposal_cusum" or
            not cfg.detector.enabled or
            manifest.get("code_fingerprint") != source_fingerprint()):
        raise ValueError("Global budget source changed scientific matching protocol")
    rows = [json.loads(s) for s in (reference/"prequential.jsonl").read_text().splitlines()
            if s.strip()]
    if len(rows) != cfg.stream.total_steps:
        raise ValueError("Incomplete selective fitting trace")
    v = []
    for k, row in enumerate(rows, 1):
        if row.get("step") != k:
            raise ValueError("Noncontiguous causal trace")
        value = float(row["applied_volatility"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid noncausal or nonfinite volatility")
        v.append(value)
    parameters = int(summary["parameters"])
    target = float(summary["posterior"]["cumulative_diffusion"]) / parameters
    base = cfg.bgd.std_init**2
    cap = cfg.diffusion.max_added_variance_ratio
    if target <= 0 or sum(v) <= 0:
        raise ValueError("Selective process Q is zero; no matching intervention identifiable")

    strength, predicted_q = solve_global_strength(v, target, base, cap)
    error = abs(predicted_q/target-1)
    return {
        "schema": "bc-validated-global-Q-strength-v1",
        "rate": rate,
        "selected_strength": strength,
        "source_fingerprint": source_fingerprint(),
        "source_run": str(reference.resolve()),
        "source_trace_sha256": sha(reference/"prequential.jsonl"),
        "source_config_digest": cfg.digest(),
        "fit_on_validation_only": True,
        "reference_cumulative_q": float(
            summary["posterior"]["cumulative_diffusion"]),
        "predicted_global_cumulative_q_open_loop": predicted_q*parameters,
        "open_loop_relative_gap": error,
        "status": "fitted_NOT_YET_independently_audited",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--rate", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = fit(args.reference, args.rate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if args.output.exists() and args.output.read_text() != value:
        raise ValueError("Global-Q calibration changed; new result root required")
    if not args.output.exists():
        with args.output.open("x") as f:
            f.write(value)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
