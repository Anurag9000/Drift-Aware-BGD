#!/usr/bin/env python3
"""Pre-registered, validation-only detector threshold selection for gradual drift.

The original stationary selector can choose a CUSUM so conservative that it
never sees gradual changes. This intervention adds *separate validation drift
traces*, after enforcing the existing stationary alarm and occupancy budgets.
It NEVER examines a scientific treatment or held-out test stream. Selection
is based on detector recall/latency ONLY, not model accuracy or retention.

Run with a frozen normalizer, separate drift-fit and drift-audit BGD traces,
then independently audit stationary false alarms with the original CLI.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from drift_aware_bgd.config import DetectorConfig, RunConfig
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM
from drift_aware_bgd.provenance import source_fingerprint


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reference(directory: Path, expected_fingerprint: str,
                   expected_bgd: dict, expected_model: dict):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = RunConfig.from_dict(manifest["config"])
    if (manifest.get("config_digest") != cfg.digest() or
            manifest.get("code_fingerprint") != expected_fingerprint or
            manifest.get("evaluation_split") != "validation" or
            manifest.get("status") != "completed" or
            cfg.bgd.backend != "original"):
        raise ValueError("Invalid validation run")
    # Dataclasses: compare exact source BGD/MLP configs, not a favorable
    # subset of learning hyperparameters.
    from dataclasses import asdict
    if (asdict(cfg.bgd) != expected_bgd or asdict(cfg.model) != expected_model or
            cfg.diffusion.mode != "none" or cfg.detector.mode != "proposal_cusum" or
            cfg.detector.enabled or cfg.stream.scenario != "balanced" or
            cfg.bgd.backend != "original"):
        raise ValueError("Requires disabled-detector, original-BGD balanced validation trace")
    summary = json.loads((directory / "summary.json").read_text())
    if (summary.get("status") != "completed" or
            summary.get("completed_steps") != cfg.stream.total_steps or
            summary.get("code_fingerprint") != expected_fingerprint):
        raise ValueError("Incomplete or stale detector-validation source")
    rows = [json.loads(x) for x in
            (directory / "prequential.jsonl").read_text().splitlines() if x]
    env = [json.loads(x) for x in
           (directory / "environment_truth.jsonl").read_text().splitlines() if x]
    if len(rows) != len(env) or len(rows) != cfg.stream.total_steps:
        raise ValueError("Incomplete passive or environment trace")
    if any(row.get("step") != k or env[k-1].get("step") != k
           for k, row in enumerate(rows, 1)):
        raise ValueError("Noncontiguous detector-validation rows")
    return cfg, rows, env, directory


def first_shift_steps(environment: list[dict]) -> list[int]:
    """Return one evaluator-known onset per stream transition.

    Gradual transitions use the contiguous ``phase == "transition"`` span.
    The drift-rate proxy can legitimately hit zero for an individual minibatch
    during one transition, so proxy threshold edges would split one event into
    many false onsets. Abrupt transitions have no transition phase; for those,
    retain the nonzero proxy rising-edge rule.
    """
    if any(row.get("phase") == "transition" for row in environment):
        starts = []
        in_transition = False
        for row in environment:
            active = row.get("phase") == "transition"
            if active and not in_transition:
                starts.append(row["step"])
            in_transition = active
        return starts

    starts = []
    previous = False
    for row in environment:
        value = float(row["true_drift_rate_proxy"])
        is_change = value > 1e-12
        if is_change and not previous:
            starts.append(row["step"])
        previous = is_change
    return starts


def replay(rows: list[dict], base: DetectorConfig, candidate: dict):
    cfg = replace(base, mode="proposal_cusum", enabled=True,
                  cusum_kappa=float(candidate["cusum_kappa"]),
                  cusum_low=float(candidate["cusum_low"]),
                  cusum_high=float(candidate["cusum_high"]))
    detector = ThreeSignalCUSUM(cfg)
    alarms = []
    for step, row in enumerate(rows, 1):
        detector.last_kl = row.get("lagged_posterior_kl")
        detector.last_conflict = row.get("lagged_gradient_conflict")
        observed = detector.observe(float(row["prequential_nll"]))
        if observed.alarm:
            alarms.append(step)
    return alarms


def detection_score(alarms: list[int], onsets: list[int], horizon: int):
    """One-to-one matching in onset-relative, nonoverlapping causal windows."""
    detected = 0
    delays = []
    consumed = set()
    for i, start in enumerate(onsets):
        stop = start + horizon
        if i+1 < len(onsets):
            stop = min(stop, onsets[i+1]-1)
        match = next((a for a in alarms if start <= a <= stop
                      and a not in consumed), None)
        if match is not None:
            detected += 1
            consumed.add(match)
            delays.append(match-start)
    return {"onsets": onsets, "horizon": horizon, "true_changes": len(onsets),
            "matched_changes": detected, "recall": (detected/len(onsets)
                                                    if onsets else None),
            "mean_delay": sum(delays)/len(delays) if delays else None,
            "unmatched_alarms": len(alarms)-detected, "alarms": len(alarms)}


def meets_ratewise_recall(score: dict, minimum: float) -> bool:
    """Require detector coverage in every registered drift regime."""
    rates = score.get("by_rate", [])
    return bool(rates) and all(
        row.get("recall") is not None and row["recall"] >= minimum
        for row in rates)


def score_candidate(candidate, base, streams):
    results = []
    for cfg, rows, environment, root in streams:
        onsets = first_shift_steps(environment)
        if len(onsets) != cfg.stream.num_domains-1:
            raise ValueError("Missing or inconsistent validation shift-onset events")
        # A gradual transition does not have an immediately identifiable
        # first-batch jump. State an explicit, R-dependent detection window.
        horizon = min(1600, max(100, cfg.stream.transition_steps))
        result = detection_score(replay(rows, base, candidate), onsets, horizon)
        result["rate"] = cfg.stream.transition_steps
        result["source"] = str(root.resolve())
        result["trace_sha256"] = sha(root / "prequential.jsonl")
        results.append(result)
    macro = sum(r["recall"] for r in results)/len(results)
    matched = sum(r["matched_changes"] for r in results)
    total = sum(r["true_changes"] for r in results)
    delays = [r["mean_delay"]/r["horizon"] for r in results
              if r["mean_delay"] is not None]
    return {"macro_recall": macro, "overall_recall": matched/total,
            "normalized_mean_detected_delay": (
                sum(delays)/len(delays) if delays else 1.),
            "by_rate": results}


def make_plan(args):
    minimum_fit_recall = getattr(args, "minimum_fit_recall_per_rate", 0.5)
    normalizer_path = Path(args.original_calibration)
    primary = json.loads(normalizer_path.read_text())
    source_fp = source_fingerprint()
    if (primary.get("code_fingerprint") != source_fp or
            primary.get("method") != "proposal_cusum" or
            not primary.get("threshold_calibration", {}).get("calibrated")):
        raise ValueError("Requires current-source frozen normalizer and stationary threshold fit")
    policy = primary["signal_policy"]
    base = DetectorConfig(**{k: v for k, v in policy.items() if v is not None},
                          calibration=primary["calibration"],
                          mode="proposal_cusum", enabled=True)
    from dataclasses import asdict
    model = primary["stationary_reference_protocol"]["model"]
    bgd = primary["stationary_reference_protocol"]["bgd"]
    fit = [read_reference(Path(p), source_fp, bgd, model) for p in args.drift_fit]
    hold = [read_reference(Path(p), source_fp, bgd, model) for p in args.drift_audit]
    fit_paths = {str(x[3].resolve()) for x in fit}
    audit_paths = {str(x[3].resolve()) for x in hold}
    if (fit_paths & audit_paths or len(fit_paths) != len(fit) or
            len(audit_paths) != len(hold)):
        raise ValueError("Detector fit and independent audit are not disjoint")
    fit_rates = {x[0].stream.transition_steps for x in fit}
    held_rates = {x[0].stream.transition_steps for x in hold}
    required = {0, 200, 3200}
    if fit_rates != required or held_rates != required:
        raise ValueError("Require all three drift regimes in both fit and heldout audit")
    stationary = primary["threshold_calibration"]
    feasible = [row for row in stationary["all_candidates"]
                if (row["false_alarms_per_1000"] <=
                    stationary["target_false_alarms_per_1000"] and
                    row["active_fraction"] <=
                    stationary["max_stationary_active_fraction"])]
    if not feasible:
        raise ValueError("No stationary-safe CUSUM candidates to evaluate")
    ranked = []
    for candidate in feasible:
        fit_score = score_candidate(candidate, base, fit)
        ranked.append({
            "candidate": candidate,
            "fit": fit_score,
        })
    qualified = [item for item in ranked if meets_ratewise_recall(
        item["fit"], minimum_fit_recall)]
    # Keep the strongest candidate for diagnosis when no candidate satisfies
    # every regime; the downstream gate will preserve evidence and stop.
    chosen = min(qualified or ranked, key=lambda item: (
        -item["fit"]["macro_recall"],
        item["fit"]["normalized_mean_detected_delay"],
        item["candidate"]["false_alarms_per_1000"],
        item["candidate"]["active_fraction"],
        item["candidate"]["cusum_kappa"],
        item["candidate"]["cusum_high"]))
    independent = score_candidate(chosen["candidate"], base, hold)
    selected = chosen["candidate"]
    proof = {
        "schema": "bc-detector-drift-validation-v1",
        "selection_scope": "Independent validation streams, NEVER scientific test",
        "source_fingerprint": source_fp,
        "original_calibration_sha256": sha(normalizer_path),
        "selected": {"cusum_kappa": selected["cusum_kappa"],
                     "cusum_low": selected["cusum_low"],
                     "cusum_high": selected["cusum_high"]},
        "fit_score": chosen["fit"],
        "fit_ratewise_recall_passed": bool(qualified),
        "minimum_fit_recall_per_rate": minimum_fit_recall,
        "independent_audit": independent,
        "candidate_count": len(ranked),
        "fitting_objective": "max macro recall among stationary-safe candidates"
                             " meeting per-rate recall floor; if none do,"
                             " retain the best candidate for diagnosis and fail closed",
        "onset_rule": "first_nonzero_environment_drift; validation_only",
        "horizon_rule": "min(1600, max(100, R))",
    }
    updated = dict(primary)
    updated["threshold_calibration"] = dict(stationary)
    updated["threshold_calibration"].update(
        selected=selected,
        selection_rule="stationary-feasible_maximum_validation_drift_macro_recall",
        drift_validation_provenance=proof)
    return updated, proof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original-calibration", required=True)
    ap.add_argument("--drift-fit", nargs=3, required=True)
    ap.add_argument("--drift-audit", nargs=3, required=True)
    ap.add_argument("--output-calibration", required=True)
    ap.add_argument("--output-audit", required=True)
    ap.add_argument("--minimum-audit-macro-recall", type=float, default=0.5)
    ap.add_argument("--minimum-fit-recall-per-rate", type=float, default=0.5)
    ap.add_argument("--minimum-audit-recall-per-rate", type=float, default=0.5)
    args = ap.parse_args()
    selected, audit = make_plan(args)
    dest = Path(args.output_audit)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as file:
        json.dump(audit, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    fit_passed = audit["fit_ratewise_recall_passed"]
    audit_passed = meets_ratewise_recall(
        audit["independent_audit"], args.minimum_audit_recall_per_rate)
    if (not fit_passed or not audit_passed or
            audit["independent_audit"]["macro_recall"] < args.minimum_audit_macro_recall):
        raise RuntimeError(
            "STOP: detector fails fit or independent per-regime validation. "
            "Do not train adaptive B/C treatments or claim H2 success. "
            f"Diagnostic audit retained at {dest}")
    out = Path(args.output_calibration)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as file:
        json.dump(selected, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    print(json.dumps({
        "status": "validation_detector_selected_pending_independent_stationary_and_closed_loop_audits",
        "calibration_path": str(out),
        "drift_audit_path": str(dest),
        "selected": audit["selected"],
        "heldout_macro_recall": audit["independent_audit"]["macro_recall"],
    }, indent=2))


if __name__ == "__main__":
    main()
