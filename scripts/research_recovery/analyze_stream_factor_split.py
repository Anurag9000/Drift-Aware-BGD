#!/usr/bin/env python3
"""Summarize the completed training-seed by transformation-seed diagnostic."""
import csv,json
from pathlib import Path
REPO=Path("/home/anurag24092/Projects/Drift-Aware-BGD")
ROOT=REPO/"results/research_recovery/calibration_diagnostics"
STATUS=ROOT/"stream_factor_split_status_20261124.csv"
OUT_JSON=REPO/"results/research_recovery/calibration_stream_factor_split_results_20261124.json"
OUT_CSV=REPO/"results/research_recovery/calibration_stream_factor_split_results_20261124.csv"
def main():
    with STATUS.open(newline="") as f: rows=list(csv.DictReader(f))
    if len(rows)!=2 or any(r["state"] not in {"completed_validated","failed"} for r in rows):
        raise SystemExit("requires two terminal cells; refusing partial analysis")
    out=[]
    for r in rows:
        run=REPO/r["run_dir"]; x={**r,"completed_steps":None,"last_completed_steps":None,"error":None,"mean_prequential_nll":None}
        if r["state"]=="completed_validated":
            d=json.loads((run/"summary.json").read_text())
            x["completed_steps"]=d.get("completed_steps");x["mean_prequential_nll"]=d.get("mean_prequential_nll")
        elif (run/"failure.json").exists():
            d=json.loads((run/"failure.json").read_text());x["last_completed_steps"]=d.get("completed_steps");x["error"]=d.get("error")
        out.append(x)
    result={"schema":"drift-aware-bgd-calibration-stream-factor-split-results-v1","classification":"exploratory diagnostic only; cannot pass registered calibration","manifest":"results/research_recovery/calibration_stream_factor_split_manifest_20261124.json","fixed":{"global_seed":9706,"mean_eta":1.0,"std_init":0.06,"batch_size":128,"mc_samples":10,"detector_enabled":False,"diffusion":"none"},"comparison":{"baseline_9706_109706":"results/research_recovery/calibration_diagnostics/stationary_cross_global9706_stream9706","new_cells":out},"interpretation_limit":"Two intervention cells at one fixed global seed; 1000-step stationary stream. Descriptive only; does not estimate general stability or pass detector calibration."}
    if OUT_JSON.exists() or OUT_CSV.exists():raise SystemExit("refuse overwrite")
    OUT_JSON.write_text(json.dumps(result,indent=2)+"\n")
    fields=["global_seed","training_seed","transformation_seed","run_dir","state","completed_steps","last_completed_steps","error","mean_prequential_nll"]
    with OUT_CSV.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in out)
    print(json.dumps({"json":str(OUT_JSON.relative_to(REPO)),"csv":str(OUT_CSV.relative_to(REPO)),"results":out},indent=2))
if __name__=="__main__":main()

