#!/usr/bin/env python3
"""Read-only historical B/C evidence audit; NEVER upgrades a legacy result.

Checks actual per-run bytes against the recorded SHA256, exact Eq.20 from
original evaluation snapshots, gradient reduction, original code fingerprint,
checkpoint presence, temporal Q allocations, and paired cumulative-Q fairness.
Output is an independent JSON report in a NEW directory. This intentionally
does not mutate original manifests, metrics, checkpoints, or scientific traces.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def jsonl(path: Path):
    with path.open("r") as file:
        for index, line in enumerate(file, 1):
            if line.strip():
                yield json.loads(line)


def proposal_eq20(evaluations: list[dict], retention: dict) -> dict:
    """Eq.20: max accuracy over post-acquisition checkpoints minus final."""
    by_step = {r["step"]: r for r in evaluations}
    if len(by_step) != len(evaluations) or not evaluations:
        raise ValueError("Missing or duplicate evaluation checkpoints")
    rows = []
    for j in retention["historical_domain_ids"]:
        source = next(
            (x for x in retention["per_domain"] if x["domain"] == j), None)
        if source is None or source.get("status") != "ok":
            raise ValueError(f"Missing historical domain {j}")
        acquired = source["reference_step"]
        if acquired not in by_step:
            raise ValueError("Missing acquisition reference checkpoint")
        future = [r["accuracies"][j] for r in evaluations if r["step"] >= acquired]
        if not future:
            raise ValueError("Missing post-acquisition evaluation")
        peak = max(future)
        final = evaluations[-1]["accuracies"][j]
        rows.append({"domain": j, "reference_step": acquired,
                     "max_post_acquisition_accuracy": peak,
                     "final_accuracy": final,
                     "eq20_forgetting": max(0., peak-final),
                     "reference_to_final": max(0., source["reference_accuracy"]-final)})
    value = sum(r["eq20_forgetting"] for r in rows) / len(rows) if rows else None
    return {"definition": "proposal_eq20_max_post_acquisition_minus_final",
            "mean": value, "per_historical_domain": rows}


def one_run(root: Path, job: dict) -> dict:
    directory = root / "runs" / job["id"]
    result = {"job": job["id"], "group": job["group"], "question": job["question"],
              "status": "missing", "problems": []}
    if not directory.is_dir():
        return result
    required = ["manifest.json", "summary.json",
                "prequential.jsonl", "evaluations.jsonl", "environment_truth.jsonl"]
    missing = [f for f in required if not (directory / f).is_file()]
    if missing:
        result.update(status="incomplete")
        result["problems"].append("missing_files:" + ",".join(missing))
        return result
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        config = manifest["config"]
        result.update(status=summary.get("status"),
                      code_fingerprint=manifest.get("code_fingerprint"),
                      batch_size=config["stream"]["batch_size"],
                      gradient_reduction=config["bgd"].get(
                          "gradient_reduction", "UNRECORDED"),
                      config_digest=manifest.get("config_digest"),
                      evaluation_split=manifest.get("evaluation_split"),
                      method=config["diffusion"]["mode"],
                      detector=config["detector"]["mode"],
                      rate=config["stream"].get("transition_steps"),
                      seed=config["seed"],
                      training_seed=config["stream"]["training_seed"],
                      steps=summary.get("completed_steps"),
                      nll=summary.get("mean_prequential_nll"),
                      retention_auc=summary.get("retention", {}).get("mean_retention_auc"),
                      reported_forgetting=summary.get(
                          "retention", {}).get("mean_final_forgetting"),
                      cumulative_Q=summary.get("posterior", {}).get(
                          "cumulative_diffusion"),
                      posterior_variance=summary.get("posterior", {}).get(
                          "mean_posterior_variance"),
                      plasticity_ratio=summary.get("posterior", {}).get(
                          "plasticity_ratio_mean"),
                      detector_recall=summary.get("detection", {}).get("recall"),
                      false_alarms=summary.get("detection", {}).get("false_alarms"),
                      detection_delay=summary.get("detection", {}).get(
                          "mean_detection_delay"))
        if summary.get("code_fingerprint") != manifest.get("code_fingerprint"):
            result["problems"].append("manifest_summary_source_fingerprint_mismatch")
        if summary.get("completed_steps") != config["stream"]["total_steps"]:
            result["problems"].append("incomplete_training_steps")
        if config["stream"]["batch_size"] != 512:
            result["problems"].append("not_batch_512")
        if summary.get("status") != "completed" or manifest.get("status") != "completed":
            result["problems"].append("not_completed")
        recorded = summary.get("completed_trace_hashes", {})
        result["trace_checks"] = {}
        for name in required[2:]:
            actual = digest(directory / name)
            supplied = recorded.get(name, {})
            matched = (supplied.get("sha256") == actual and
                       supplied.get("bytes") == (directory / name).stat().st_size)
            result["trace_checks"][name] = {
                "sha256": actual, "matches_recorded": matched}
            if not matched:
                result["problems"].append(f"tampered_or_unverifiable_trace:{name}")
        checkpoint = directory / "training_checkpoint.pt"
        stored = summary.get("completed_checkpoint_record") or {}
        result["checkpoint_available"] = checkpoint.is_file()
        if checkpoint.is_file():
            result["checkpoint_matches"] = (digest(checkpoint) == stored.get("sha256"))
            if not result["checkpoint_matches"]:
                result["problems"].append("checkpoint_digest_mismatch")
        else:
            result["problems"].append("checkpoint_not_available_in_result_copy")
        evaluations = list(jsonl(directory / "evaluations.jsonl"))
        result["evaluator_checkpoints"] = len(evaluations)
        result["eq20"] = proposal_eq20(evaluations, summary["retention"])
        if result["eq20"]["mean"] is not None and result["reported_forgetting"] is not None:
            result["forgetting_definition_gap"] = (
                result["eq20"]["mean"] - result["reported_forgetting"])
        p_count = 0
        sum_added_mean = 0.
        gate_floor_sum = 0.
        gate_unit_sum = 0.
        gated_rows = 0
        for index, row in enumerate(jsonl(directory / "prequential.jsonl"), 1):
            if row.get("step") != index:
                result["problems"].append("noncontiguous_prequential_steps")
                break
            q = row.get("added_variance_mean")
            if q is not None:
                if not isinstance(q, (int, float)) or not math.isfinite(q) or q < 0:
                    result["problems"].append("nonfinite_process_variance")
                    break
                sum_added_mean += float(q)
            if "gate_at_floor_fraction" in row:
                gate_floor_sum += row["gate_at_floor_fraction"]
                gate_unit_sum += row["gate_near_unit_fraction"]
                gated_rows += 1
            p_count += 1
        result["prequential_steps_read"] = p_count
        if p_count != summary.get("completed_steps"):
            result["problems"].append("incomplete_prequential")
        if result["cumulative_Q"] is not None and summary.get("parameters"):
            estimated = sum_added_mean * summary["parameters"]
            result["integrated_trace_Q"] = estimated
            if not math.isclose(estimated, result["cumulative_Q"],
                                rel_tol=1e-3, abs_tol=1e-6):
                result["problems"].append("process_Q_trace_summary_disagreement")
        result["gate_floor_fraction_avg"] = (
            gate_floor_sum/gated_rows if gated_rows else None)
        result["gate_unit_fraction_avg"] = (
            gate_unit_sum/gated_rows if gated_rows else None)
        if not gated_rows and result["method"] == "proposal_selective":
            result["problems"].append("missing_parameter_gate_heterogeneity_trace")
        if result["gradient_reduction"] == "mean":
            result["problems"].append(
                "non_source_original_loss_reduction: mean; do not pool with sum")
    except Exception as error:
        result["status"] = "invalid"
        result["problems"].append(f"unhandled_audit_error:{type(error).__name__}:{error}")
    return result


def comparisons(records):
    primary = [r for r in records if r["group"] == "primary" and
               r.get("status") == "completed"]
    cells = defaultdict(dict)
    for record in primary:
        cells[record["rate"]][record["method"]] = record
    table = []
    for rate, methods in sorted(cells.items()):
        original = methods.get("none")
        selective = methods.get("proposal_selective")
        constant = methods.get("proposal_constant")
        global_q = methods.get("proposal_global")
        row = {"rate": rate, "methods_present": sorted(methods)}
        if original and selective:
            row["delta_nll_selective_minus_original"] = (
                selective["nll"] - original["nll"])
            row["delta_retention_selective_minus_original"] = (
                selective["retention_auc"] - original["retention_auc"])
            row["delta_eq20_selective_minus_original"] = (
                selective["eq20"]["mean"] - original["eq20"]["mean"])
            row["same_executed_source"] = (
                selective.get("code_fingerprint") ==
                original.get("code_fingerprint"))
        if constant and selective:
            a, b = constant["cumulative_Q"], selective["cumulative_Q"]
            row["constant_over_selective_cumulative_Q"] = (
                a/b if b and b > 0 else None)
        if global_q and selective:
            a, b = global_q["cumulative_Q"], selective["cumulative_Q"]
            row["global_over_selective_cumulative_Q"] = (
                a/b if b and b > 0 else None)
        table.append(row)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True,
                        help="New report file OUTSIDE the legacy-root")
    args = parser.parse_args()
    root = args.legacy_root.resolve()
    dest = args.report.resolve()
    if dest == root or root in dest.parents:
        parser.error("Refusing to write any analysis into the immutable legacy root")
    registry = json.loads((root / "plan.json").read_text())
    if len(registry.get("jobs", [])) != 67:
        raise ValueError("Require the frozen 67-job catalog, not guessed run names")
    results = [one_run(root, job) for job in registry["jobs"]]
    complete = sum(r.get("status") == "completed" for r in results)
    source_ids = Counter(r.get("code_fingerprint") for r in results
                         if r.get("code_fingerprint"))
    payload = {
        "schema": "bc-read-only-evidence-audit-v1",
        "claim": "Descriptive analysis, NOT proof of reproducibility or superiority",
        "planned_jobs": len(results), "completed_summaries": complete,
        "source_fingerprints": dict(source_ids),
        "all_completed_have_pushed_checkpoints": all(
            r.get("checkpoint_available") for r in results
            if r.get("status") == "completed"),
        "any_blockers": any(r.get("problems") for r in results),
        "primary_comparisons": comparisons(results),
        "jobs": results,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as file:
        json.dump(payload, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({
        "status": "audit_completed_with_blockers" if payload["any_blockers"] else
                  "trace_integrity_audit_passed",
        "planned": len(results), "completed": complete,
        "source_fingerprints": dict(source_ids),
        "report": str(dest),
    }, indent=2))
    if payload["any_blockers"]:
        print("WARNING: evidence blockers must be resolved; old runs remain immutable.")


if __name__ == "__main__":
    main()
