#!/usr/bin/env python3
"""Descriptive aggregation of two frozen sampler panels with different global RNG pairings."""
import csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
INPUTS={
 "init_post_9707":ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_results_20261124.json",
 "init_post_9706":ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_rng9706_results_20261124.json",
}
JSON_OUT=ROOT/"results/research_recovery/calibration_stationary_sampler_two_rng_panels_20261124.json"
CSV_OUT=ROOT/"results/research_recovery/calibration_stationary_sampler_two_rng_panels_20261124.csv"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if JSON_OUT.exists() or CSV_OUT.exists():raise SystemExit("refusing overwrite existing aggregate")
 panels={}; rows=[]
 for name,path in INPUTS.items():
  d=json.loads(path.read_text()); rs=d["results"]
  if len(rs)!=25 or len({r["training_seed"] for r in rs})!=25:raise SystemExit("invalid panel size/seed identity: "+str(path))
  succ=[]
  for r in rs:
   q=r["queue_state"]=="completed_validated";v=r["replacement_state"]=="completed_validated"
   succ.append((q,v));rows.append({"rng_panel":name,"training_seed":r["training_seed"],"queue_state":r["queue_state"],"replacement_state":r["replacement_state"],"queue_trace_records":r["queue_trace_records"],"replacement_trace_records":r["replacement_trace_records"],"queue_completed":q,"replacement_completed":v,"queue_control_reused":r.get("queue_control_reused",r.get("queue_control_reused",None))})
  counts={"queue_failed__replacement_completed":sum(not q and v for q,v in succ),"queue_completed__replacement_failed":sum(q and not v for q,v in succ),"both_completed":sum(q and v for q,v in succ),"both_failed":sum(not q and not v for q,v in succ)}
  panels[name]={"source":str(path.relative_to(ROOT)),"sha256":sha(path),"pairs":len(rs),"queue_completed":sum(q for q,v in succ),"replacement_completed":sum(v for q,v in succ),"paired_outcome_counts":counts}
 counts={k:sum(v["paired_outcome_counts"][k] for v in panels.values()) for k in next(iter(panels.values()))["paired_outcome_counts"]}
 result={"schema":"drift-aware-bgd-two-rng-sampler-panel-descriptive-aggregation-v1","classification":"descriptive diagnostic aggregation only; not a gate, preregistered inference, or proof of sampler repair","panels":panels,"total_paired_cells":len(rows),"queue_completed":sum(v["queue_completed"] for v in panels.values()),"replacement_completed":sum(v["replacement_completed"] for v in panels.values()),"paired_outcome_counts":counts,"interpretation":"Across two fixed initialization/posterior RNG pairings, replacement completes more cells in aggregate, but per-panel differences are small and discordant outcomes occur in both directions. Training stream seeds repeat across panels, so the 50 rows are not 50 independent stream seeds. The sampler changes seed-specific numerical trajectories; it does not establish stable calibration. No pilot or primary authorization follows.","limitations":["Only two fixed initialization/posterior RNG pairings were studied.","The same 25 training seeds recur across panels, so pooled counts are descriptive and not independent-sample inference.","The first panel reuses ten frozen queue controls; the second panel reuses ten frozen queue controls. Other queue cells and replacement cells are fresh runs.","Failure causes are numerical divergence/nonfinite posterior or surprise, not scheduler/launcher errors.","This stationary single-source intervention does not reproduce the multi-source gradual-drift calibration or the full original FOO-VB protocol."],"results_csv":str(CSV_OUT.relative_to(ROOT))}
 JSON_OUT.write_text(json.dumps(result,indent=2)+"\n")
 with CSV_OUT.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({k:result[k] for k in ("total_paired_cells","queue_completed","replacement_completed","paired_outcome_counts")},indent=2))
if __name__=="__main__":main()
