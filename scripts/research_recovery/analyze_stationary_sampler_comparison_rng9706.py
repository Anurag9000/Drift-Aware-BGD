#!/usr/bin/env python3
"""Independent analyzer for the frozen stationary sampler comparison."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MP=ROOT/"results/research_recovery/stationary_sampler_comparison_rng9706_manifest_20261124.json"
RUNNER=ROOT/"scripts/research_recovery/stationary_sampler_comparison_rng9706.py"
OLDM=ROOT/"results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json"
OLDR=ROOT/"results/research_recovery/calibration_stability_rng_10seed_results_20261124.json"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jl(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def check_truth(path,expected_records=None):
    rows=jl(path)
    if expected_records is not None and len(rows)!=expected_records:raise SystemExit("truth/trace record count mismatch: "+str(path))
    for row in rows:
        if row.get("phase")!="hold" or any(int(x)!=0 for x in row.get("source_domains",[])):
            raise SystemExit("nonstationary or wrong-domain truth: "+str(path))
    return rows
def status_for(cell):
    p=ROOT/cell["status_json"]
    if not p.is_file():raise SystemExit("missing status "+str(p))
    s=json.loads(p.read_text())
    for k in ("variant","training_seed","initialization_seed","posterior_rng_seed"):
        if s.get(k)!=cell[k]:raise SystemExit("status identity mismatch "+k)
    if sha(ROOT/cell["config"])!=cell["config_sha256"]:raise SystemExit("config hash mismatch")
    cfg=json.loads((ROOT/cell["config"]).read_text())
    if cfg["seed"]!=cell["training_seed"] or cfg["stream"]["training_seed"]!=cell["training_seed"]:
        raise SystemExit("config seed mismatch")
    run=ROOT/cell["output_dir"]
    truth=check_truth(run/"environment_truth.jsonl",s["trace_records"])
    md=json.loads((run/"manifest.json").read_text())
    if s["state"] not in {"completed_validated","failed"}:raise SystemExit("unexpected worker state")
    if s["state"]=="completed_validated":
        ext=md.get("external_rng_override",{})
        if ext.get("initialization_seed")!=cell["initialization_seed"] or ext.get("posterior_rng_seed")!=cell["posterior_rng_seed"]:
            raise SystemExit("run manifest RNG override mismatch")
        if cell["variant"]=="replacement":
            stream=md.get("external_stream_override",{})
            if stream.get("worker_sha256")!=json.loads(MP.read_text())["worker_sha256"]:
                raise SystemExit("replacement stream provenance mismatch")
    return s,truth
def reused_status(pair):
    q=pair["queue_control"]
    oldm=json.loads(OLDM.read_text());oldr=json.loads(OLDR.read_text())
    planned=next(x for x in oldm["cells"] if x["training_seed"]==pair["training_seed"] and
      x["initialization_seed"]==pair["initialization_seed"] and
      x["posterior_rng_seed"]==pair["posterior_rng_seed"])
    result=next(x for x in oldr["cells"] if x["training_seed"]==pair["training_seed"] and
      x["initialization_seed"]==pair["initialization_seed"] and
      x["posterior_rng_seed"]==pair["posterior_rng_seed"])
    if planned["config"]!=q["config"] or planned["output_dir"]!=q["output_dir"] or result["run_dir"]!=q["output_dir"]:
        raise SystemExit("reused queue identity mismatch")
    if sha(ROOT/q["config"])!=q["config_sha256"] or q["config_sha256"]!=planned["config_sha256"]:
        raise SystemExit("reused queue config hash mismatch")
    if result["state"] not in {"completed_validated","failed"}:raise SystemExit("unexpected reused queue state")
    md=json.loads((ROOT/q["output_dir"]/"manifest.json").read_text())
    if result["state"]=="completed_validated":
        ext=md.get("external_rng_override",{})
        if ext.get("initialization_seed")!=pair["initialization_seed"] or ext.get("posterior_rng_seed")!=pair["posterior_rng_seed"]:
            raise SystemExit("reused queue RNG provenance mismatch")
    truth=check_truth(ROOT/q["output_dir"]/"environment_truth.jsonl",result["trace_records"])
    return result,truth
def main():
    m=json.loads(MP.read_text())
    if sha(RUNNER)!=m["worker_sha256"]:raise SystemExit("frozen runner hash mismatch")
    cells={(c["variant"],c["training_seed"]):c for c in m["cells"]}
    if len(cells)!=len(m["cells"]):raise SystemExit("duplicate manifest cell identity")
    rows=[]
    for seed in range(9706,9731):
        pair=m["pairs"][str(seed)]
        repl,rt=status_for(cells[("replacement",seed)])
        qref=pair["queue_control"]
        if qref is not None:
            if qref.get("source")!="reused_validated_factorial_cell":raise SystemExit("bad reused control marker")
            queue,qt=reused_status(pair)
        else:
            queue,qt=status_for(cells[("queue",seed)])
        rows.append({
          "training_seed":seed,"queue_state":queue["state"],
          "queue_trace_records":queue["trace_records"],
          "queue_completed_steps_field":queue.get("completed_steps"),
          "queue_mean_prequential_nll":queue.get("mean_prequential_nll"),
          "replacement_state":repl["state"],
          "replacement_trace_records":repl["trace_records"],
          "replacement_completed_steps_field":repl.get("completed_steps"),
          "replacement_mean_prequential_nll":repl.get("mean_prequential_nll"),
          "queue_error":queue.get("error"),"replacement_error":repl.get("error"),
          "stationary_environment_verified":True,
          "same_source_indices":len(qt)==len(rt) and all(a.get("source_indices")==b.get("source_indices") for a,b in zip(qt,rt)),
          "queue_control_reused":qref is not None})
    counts={}
    for r in rows:
        k=r["queue_state"]+"__"+r["replacement_state"];counts[k]=counts.get(k,0)+1
    result={"schema":"drift-aware-bgd-stationary-sampler-comparison-results-v1",
      "classification":"exploratory root-cause diagnostic; cannot pass calibration",
      "manifest":str(MP.relative_to(ROOT)),"manifest_sha256":sha(MP),
      "runner_sha256":m["worker_sha256"],"analyzer":str(Path(__file__).resolve().relative_to(ROOT)),
      "analyzer_sha256":sha(__file__),"seed_count":len(rows),
      "paired_outcome_counts":counts,
      "queue_completed":sum(r["queue_state"]=="completed_validated" for r in rows),
      "replacement_completed":sum(r["replacement_state"]=="completed_validated" for r in rows),
      "interpretation_limits":m["interpretation_limits"],
      "caveat":"Per-run completed_steps fields are reported as recorded by each source manifest and may differ in failure-step convention; prequential trace record counts are the directly verified counts. NLL differences across different sample orders are descriptive and not paired inferential estimates.",
      "results":rows}
    jp=ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_rng9706_results_20261124.json"
    cp=ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_rng9706_results_20261124.csv"
    jp.write_text(json.dumps(result,indent=2)+"\n")
    with cp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({"results":str(jp.relative_to(ROOT)),"seed_count":len(rows),
      "paired_outcome_counts":counts,"queue_completed":result["queue_completed"],
      "replacement_completed":result["replacement_completed"]},indent=2))
if __name__=="__main__":main()
