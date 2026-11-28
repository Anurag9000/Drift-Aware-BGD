import csv, hashlib, json
from pathlib import Path
root=Path.cwd()
comparisons=[
 {"queue_order_seed":9706,"upstream":"results/research_recovery/calibration_diagnostics/stationary_upstream_step_queue9706_mix9707_seed9707_20261124","adapter":"results/research_recovery/calibration_diagnostics/stationary_seed9707_queue9706_mix9707_20261124","adapter_steps":1000},
 {"queue_order_seed":9707,"upstream":"results/research_recovery/calibration_diagnostics/stationary_upstream_step_queue9707_mix9707_seed9707_20261124","adapter":"results/proposal_stationary_audit_9707","adapter_steps":16},
]
out=[]
for c in comparisons:
 u=root/c["upstream"]; a=root/c["adapter"]
 ue=(u/"environment_truth.jsonl").read_bytes().splitlines(); ae=(a/"environment_truth.jsonl").read_bytes().splitlines()
 n=min(len(ue),len(ae)); prefix=ue[:n]==ae[:n]
 ut=(u/"prequential.jsonl").read_bytes().splitlines(); at=(a/"prequential.jsonl").read_bytes().splitlines(); nt=min(len(ut),len(at))
 out.append({"queue_order_seed":c["queue_order_seed"],"upstream_run":c["upstream"],"adapter_reference_run":c["adapter"],"upstream_steps":len(ut),"adapter_steps":len(at),"environment_truth_records_compared":n,"environment_truth_common_prefix_identical":prefix,"environment_truth_full_files_identical":ue==ae,"upstream_truth_sha256":hashlib.sha256((u/"environment_truth.jsonl").read_bytes()).hexdigest(),"adapter_truth_sha256":hashlib.sha256((a/"environment_truth.jsonl").read_bytes()).hexdigest(),"trace_records_compared":nt,"same_numeric_trace_prefix":ut[:nt]==at[:nt],"upstream_final_state":json.loads((u/"run_summary.json").read_text()).get("state") if (u/"run_summary.json").exists() else None})
script=Path(__file__).read_bytes()
d={"audit_script":"scripts/research_recovery/analyze_upstream_step_prefix_audit.py","schema":"drift-aware-bgd-upstream-adapter-prefix-audit-v1","classification":"exploratory implementation comparison; not calibration evidence","source_fingerprint":"6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa","audit_code_sha256":hashlib.sha256(script).hexdigest(),"method":"Compare deterministic environment-truth records only through the shorter run; full files are expected to differ when one optimizer fails earlier. Also compare numeric trace equality separately.","results":out,"interpretation":"For both matched queue seeds, environment-truth common prefixes match exactly. Queue=9706 matches all 1,000 truth records; queue=9707 matches the 12 records executed by pinned upstream before its step-13 failure. Full truth files differ for queue=9707 because the adapter reference advanced four additional steps before failing. The numeric optimizer trajectories need not match: pinned upstream and stable algebraic adapter differ by floating-point rounding from the first update. This supports matched inputs over observed steps, but is not evidence that the backend caused the source-order instability."}
Path("results/research_recovery/calibration_upstream_step_prefix_audit_20261124.json").write_text(json.dumps(d,indent=2)+"\n")
with Path("results/research_recovery/calibration_upstream_step_prefix_audit_20261124.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(json.dumps(d,indent=2))
