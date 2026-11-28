#!/usr/bin/env python3
"""Audit paired upstream-step and stable-adapter results across ten streams."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MP=ROOT/"results/research_recovery/calibration_pinned_upstream_rng_comparison_manifest_20261124.json"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonl(p): return [json.loads(x) for x in p.read_text().splitlines()]
def mean_nll(records):
    vals=[float(x["prequential_nll"]) for x in records if x.get("prequential_nll") is not None]
    return sum(vals)/len(vals) if vals else None
def main():
    m=json.loads(MP.read_text())
    if sha(ROOT/m["worker"])!=m["worker_sha256"]: raise SystemExit("worker hash mismatch")
    adapter_plan=json.loads((ROOT/m["paired_adapter_manifest"]).read_text())
    adapter_summary=json.loads((ROOT/"results/research_recovery/calibration_stability_rng_10seed_results_20261124.json").read_text())
    rows=[]
    for c in m["cells"]:
        up=ROOT/c["output_dir"]; ad=ROOT/c["adapter_reference"]; sp=ROOT/c["status_json"]
        if not sp.is_file(): raise SystemExit("missing upstream cell status: "+str(sp))
        config=ROOT/c["config"]
        if sha(config)!=c["config_sha256"]: raise SystemExit("upstream config hash mismatch")
        us=json.loads(sp.read_text())
        ump=up/"manifest.json"
        if not ump.is_file(): raise SystemExit("missing upstream run manifest: "+str(ump))
        um=json.loads(ump.read_text())
        if us.get("training_seed")!=c["training_seed"] or us.get("initialization_seed")!=c["initialization_seed"] or us.get("posterior_rng_seed")!=c["posterior_rng_seed"]:
            raise SystemExit("upstream status RNG identity mismatch")
        if us["state"] not in {"completed_validated","failed"}: raise SystemExit("unexpected upstream state")
        if us["state"]=="completed_validated":
            if um.get("optimizer_step_override",{}).get("worker_sha256")!=m["worker_sha256"]: raise SystemExit("upstream step provenance mismatch")
            rng=um.get("external_rng_override",{})
            if rng.get("initialization_seed")!=c["initialization_seed"] or rng.get("posterior_rng_seed")!=c["posterior_rng_seed"]: raise SystemExit("upstream manifest RNG mismatch")
        elif not (up/"failure.json").is_file():
            raise SystemExit("failed upstream run lacks failure record")
        adapter=next(x for x in adapter_summary["cells"] if x["training_seed"]==c["training_seed"] and x["initialization_seed"]==c["initialization_seed"] and x["posterior_rng_seed"]==c["posterior_rng_seed"])
        planned=next(x for x in adapter_plan["cells"] if x["training_seed"]==c["training_seed"] and x["initialization_seed"]==c["initialization_seed"] and x["posterior_rng_seed"]==c["posterior_rng_seed"])
        if adapter["run_dir"]!=c["adapter_reference"] or planned["output_dir"]!=c["adapter_reference"]: raise SystemExit("adapter result identity mismatch")
        adapter_config=ROOT/planned["config"]
        if sha(adapter_config)!=planned["config_sha256"]: raise SystemExit("adapter config hash mismatch")
        if adapter.get("training_seed")!=c["training_seed"] or adapter.get("initialization_seed")!=c["initialization_seed"] or adapter.get("posterior_rng_seed")!=c["posterior_rng_seed"]: raise SystemExit("adapter result RNG identity mismatch")
        if adapter.get("state") not in {"completed_validated", "failed"}: raise SystemExit("unexpected adapter result state")
        expected_trace_records=adapter.get("completed_steps", 0) - (1 if adapter.get("state")=="failed" else 0)
        if adapter.get("trace_records")!=expected_trace_records: raise SystemExit("adapter result trace/step count mismatch")
        amp=ad/"manifest.json"
        if not amp.is_file(): raise SystemExit("missing adapter run manifest")
        am=json.loads(amp.read_text())
        if adapter["state"]=="completed_validated":
            arng=am.get("external_rng_override",{})
            if arng.get("initialization_seed")!=c["initialization_seed"] or arng.get("posterior_rng_seed")!=c["posterior_rng_seed"]: raise SystemExit("adapter manifest RNG mismatch")
        tu=jsonl(up/"environment_truth.jsonl"); ta=jsonl(ad/"environment_truth.jsonl")
        xu=jsonl(up/"prequential.jsonl"); xa=jsonl(ad/"prequential.jsonl")
        if len(tu)!=len(xu) or len(ta)!=len(xa): raise SystemExit("trace/truth record count mismatch")
        n=min(len(tu),len(ta),len(xu),len(xa))
        if not n: raise SystemExit("no matched truth/trace evidence")
        if tu[:n]!=ta[:n]: raise SystemExit("environment-truth prefix mismatch for training seed "+str(c["training_seed"]))
        nu=mean_nll(xu[:n]); na=mean_nll(xa[:n])
        rows.append({
            "training_seed":c["training_seed"],
            "upstream_state":us["state"],"upstream_completed_steps":len(xu),
            "adapter_state":adapter["state"],"adapter_completed_steps":adapter["completed_steps"],
            "common_records":n,"environment_truth_prefix_identical":True,
            "common_prefix_mean_nll_upstream":nu,"common_prefix_mean_nll_adapter":na,
            "common_prefix_upstream_minus_adapter_nll":nu-na,
            "upstream_full_trace_sha256":sha(up/"prequential.jsonl"),
            "adapter_full_trace_sha256":sha(ad/"prequential.jsonl"),
            "upstream_error":us.get("error")
        })
    counts={}
    for r in rows:
        key=r["upstream_state"]+"__"+r["adapter_state"];counts[key]=counts.get(key,0)+1
    result={"schema":"drift-aware-bgd-pinned-upstream-rng-comparison-results-v1",
        "classification":"exploratory matched backend diagnostic; cannot pass calibration",
        "manifest":str(MP.relative_to(ROOT)),"manifest_sha256":sha(MP),
        "analysis_script":"scripts/research_recovery/analyze_pinned_upstream_rng_comparison.py",
        "analysis_script_sha256":sha(Path(__file__)),"hypothesis":m["hypothesis"],
        "cell_count":len(rows),"paired_outcome_counts":counts,"results":rows,
        "interpretation_limit":m["analysis_limits"]}
    jp=ROOT/"results/research_recovery/calibration_pinned_upstream_rng_comparison_results_20261124.json"
    cp=ROOT/"results/research_recovery/calibration_pinned_upstream_rng_comparison_results_20261124.csv"
    jp.write_text(json.dumps(result,indent=2)+chr(10))
    with cp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({"results":str(jp.relative_to(ROOT)),"paired_outcome_counts":counts,
        "all_truth_prefixes_identical":all(r["environment_truth_prefix_identical"] for r in rows)},indent=2))
if __name__=="__main__": main()
