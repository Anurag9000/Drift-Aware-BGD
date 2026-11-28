#!/usr/bin/env python3
"""Summarize the completed crossed global-seed by training-seed diagnostic."""
import csv
import json
from pathlib import Path

REPO = Path("/home/anurag24092/Projects/Drift-Aware-BGD")
ROOT = REPO / "results/research_recovery/calibration_diagnostics"
STATUS = ROOT / "seed_cross_status_20261124.csv"
OUT_JSON = REPO / "results/research_recovery/calibration_seed_cross_results_20261124_v2.json"
OUT_CSV = REPO / "results/research_recovery/calibration_seed_cross_results_20261124_v2.csv"

def main():
    with STATUS.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 4 or any(r["state"] not in {"completed_validated", "failed"} for r in rows):
        raise SystemExit("requires four terminal cells; refusing partial analysis")
    out = []
    for r in rows:
        run = REPO / r["run_dir"]
        x = {**r, "completed_steps": None, "last_completed_steps": None, "mean_prequential_nll": None,
             "mean_prequential_accuracy": None, "failure_step": None}
        summary = run / "summary.json"
        failure = run / "failure.json"
        if r["state"] == "completed_validated":
            d = json.loads(summary.read_text())
            x.update({"completed_steps":d.get("completed_steps"),
                      "mean_prequential_nll":d.get("mean_prequential_nll"),
                      "mean_prequential_accuracy":d.get("mean_prequential_accuracy")})
        elif failure.exists():
            d = json.loads(failure.read_text())
            x["failure_step"] = d.get("step",d.get("failed_at_step"))
            x["last_completed_steps"] = d.get("completed_steps")
        out.append(x)
    matrix = {(int(r["global_seed"]),int(r["training_seed"])):r for r in out}
    result = {
        "schema":"drift-aware-bgd-calibration-seed-cross-results-v1",
        "classification":"exploratory diagnostic only; cannot pass or replace registered calibration",
        "manifest":"results/research_recovery/calibration_seed_cross_manifest_20261124.json",
        "fixed":{"batch_size":128,"mean_eta":1.0,"std_init":0.06,"mc_samples":10,"diffusion":"none","detector_enabled":False},
        "interpretation_limit":"Two seed levels per factor and 1000 steps; descriptive diagnostic for this instability only. It does not estimate general stability or validate detector calibration.",
        "outcomes":out,
        "matrix":{"global_seed_by_training_seed":{f"{g}x{t}":{"state":matrix[(g,t)]["state"],"failure_step":matrix[(g,t)]["failure_step"],"last_completed_steps":matrix[(g,t)]["last_completed_steps"],"mean_prequential_nll":matrix[(g,t)]["mean_prequential_nll"]} for g in (9706,9707) for t in (9706,9707)}}
    }
    if OUT_JSON.exists() or OUT_CSV.exists():
        raise SystemExit("refusing to overwrite existing analysis files")
    OUT_JSON.write_text(json.dumps(result,indent=2)+"\n")
    fields=["global_seed","training_seed","run_dir","state","completed_steps","failure_step","last_completed_steps","mean_prequential_nll","mean_prequential_accuracy"]
    with OUT_CSV.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in out)
    print(json.dumps({"json":str(OUT_JSON.relative_to(REPO)),"csv":str(OUT_CSV.relative_to(REPO)),"matrix":result["matrix"]},indent=2))

if __name__ == "__main__":
    main()

