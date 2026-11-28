#!/usr/bin/env python3
"""Summarize the completed exploratory B128 posterior-scale replication."""
import csv
import json
import statistics
from pathlib import Path

REPO = Path("/home/anurag24092/Projects/Drift-Aware-BGD")
ROOT = REPO / "results/research_recovery/calibration_diagnostics"
STATUS = ROOT / "scale_replication_status_20261124.csv"
MANIFEST = REPO / "results/research_recovery/calibration_scale_replication_manifest_20261124.json"
OUT_JSON = REPO / "results/research_recovery/calibration_scale_replication_results_20261124.json"
OUT_CSV = REPO / "results/research_recovery/calibration_scale_replication_results_20261124.csv"

def main():
    if not STATUS.is_file():
        raise SystemExit(f"status file missing: {STATUS}")
    with STATUS.open(newline="") as f:
        status = list(csv.DictReader(f))
    expected = 10
    if len(status) != expected:
        raise SystemExit(f"expected {expected} terminal rows; found {len(status)}")
    allowed = {"completed_validated", "failed"}
    if any(r["state"] not in allowed for r in status):
        raise SystemExit("nonterminal run status found; refusing to summarize")
    manifest = json.loads(MANIFEST.read_text())
    cells = []
    for row in status:
        run = REPO / row["run_dir"]
        summary_path = run / "summary.json"
        failure_path = run / "failure.json"
        result = {**row, "steps": None, "mean_prequential_nll": None,
                  "mean_prequential_accuracy": None, "final_domain0_accuracy": None,
                  "final_all_domain_accuracy": None, "final_ece": None, "failure_step": None}
        if row["state"] == "completed_validated":
            if not summary_path.is_file():
                raise SystemExit(f"validated run has no summary: {summary_path}")
            d = json.loads(summary_path.read_text())
            if d.get("status") != "completed":
                raise SystemExit(f"summary status mismatch: {summary_path}")
            result.update({
                "steps": d.get("completed_steps"),
                "mean_prequential_nll": d.get("mean_prequential_nll"),
                "mean_prequential_accuracy": d.get("mean_prequential_accuracy"),
                "final_domain0_accuracy": next((x.get("final_accuracy") for x in d.get("retention", {}).get("per_domain", []) if x.get("domain") == 0), None),
                "final_all_domain_accuracy": d.get("retention", {}).get("final_mean_accuracy_all_domains"),
                "final_ece": d.get("final_mean_ece"),
            })
        elif failure_path.is_file():
            d = json.loads(failure_path.read_text())
            result["failure_step"] = d.get("step", d.get("failed_at_step"))
        cells.append(result)
    by_seed = {}
    for r in cells:
        level = {"0p06": "0.06", "0p015": "0.015"}.get(r["std_init"], r["std_init"])
        by_seed.setdefault(int(r["seed"]), {})[level] = r
    pairs = []
    for seed, values in sorted(by_seed.items()):
        a, b = values.get("0.06"), values.get("0.015")
        if a is None or b is None:
            raise SystemExit(f"incomplete paired seed {seed}")
        pairs.append({
            "seed": seed,
            "std_0p06_state": a["state"],
            "std_0p06_failure_step": a["failure_step"],
            "std_0p06_nll": a["mean_prequential_nll"],
            "std_0p015_state": b["state"],
            "std_0p015_failure_step": b["failure_step"],
            "std_0p015_nll": b["mean_prequential_nll"],
            "paired_nll_difference_only_if_both_valid": (
                float(b["mean_prequential_nll"]) - float(a["mean_prequential_nll"])
                if a["state"] == b["state"] == "completed_validated" else None
            ),
        })
    completed = [r for r in cells if r["state"] == "completed_validated"]
    outcomes = {}
    for level in ("0.06", "0.015"):
        tag = {"0.06": "0p06", "0.015": "0p015"}[level]
        rs = [r for r in cells if r["std_init"] == tag]
        valid = [r for r in rs if r["state"] == "completed_validated"]
        outcomes[level] = {
            "completed_validated": len(valid),
            "failed": len(rs) - len(valid),
            "median_nll_among_validated_only": statistics.median(float(r["mean_prequential_nll"]) for r in valid) if valid else None,
            "median_prequential_accuracy_among_validated_only": statistics.median(float(r["mean_prequential_accuracy"]) for r in valid) if valid else None,
        }
    result = {
        "schema": "drift-aware-bgd-calibration-scale-replication-results-v1",
        "classification": "exploratory diagnostic only; does not pass or replace registered calibration",
        "source_fingerprint": manifest["source_fingerprint"],
        "design_manifest": str(MANIFEST.relative_to(REPO)),
        "status_csv": str(STATUS.relative_to(REPO)),
        "seed_count": len(pairs),
        "paired_outcomes": outcomes,
        "paired_seeds": pairs,
        "interpretation_limit": "Descriptive fixed-seed replication on stationary TaskFreeStream; scale levels are diagnostic interventions, not selection evidence for scientific test runs. Failed-run outcomes are retained and not imputed. Successful-run medians exclude failures and are survivor summaries.",
        "runs": cells,
    }
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit("refusing to overwrite existing results")
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    fields = ["seed", "std_init", "run_dir", "state", "steps", "failure_step", "mean_prequential_nll", "mean_prequential_accuracy", "final_domain0_accuracy", "final_all_domain_accuracy", "final_ece"]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows({k:r.get(k) for k in fields} for r in cells)
    print(json.dumps({"json":str(OUT_JSON.relative_to(REPO)),"csv":str(OUT_CSV.relative_to(REPO)),"seed_count":len(pairs),"outcomes":outcomes}, indent=2))

if __name__ == "__main__":
    main()

