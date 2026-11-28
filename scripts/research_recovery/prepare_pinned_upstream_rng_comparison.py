#!/usr/bin/env python3
"""Freeze ten pinned-upstream runs paired to existing adapter RNG cells."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
base=ROOT/"results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json"
result_path=ROOT/"results/research_recovery/calibration_stability_rng_10seed_results_20261124.json"
old=json.loads(result_path.read_text());base_manifest=json.loads(base.read_text());cells=[]
for train_seed in old["factor_levels"]["training_seed"]:
 ref=next(c for c in old["cells"] if c["training_seed"]==train_seed and c["initialization_seed"]==9707 and c["posterior_rng_seed"]==9707)
 plan=next(c for c in base_manifest["cells"] if c["training_seed"]==train_seed and c["initialization_seed"]==9707 and c["posterior_rng_seed"]==9707)
 rp=ROOT/plan["config"];cfg=json.loads(rp.read_text())
 cfg["output_dir"]=f"results/research_recovery/calibration_diagnostics/stationary_upstream_rng_train{train_seed}_init9707_post9707_20261124"
 cp=ROOT/f"configs/research_recovery/stationary_upstream_rng_train{train_seed}_init9707_post9707_20261124.json"
 cp.write_text(json.dumps(cfg,indent=2)+"\n")
 cells.append({"training_seed":train_seed,"initialization_seed":9707,"posterior_rng_seed":9707,"adapter_reference":ref["run_dir"],"config":str(cp.relative_to(ROOT)),"config_sha256":hashlib.sha256(cp.read_bytes()).hexdigest(),"output_dir":cfg["output_dir"],"status_json":cfg["output_dir"]+".status.json"})
worker=ROOT/"scripts/research_recovery/run_pinned_upstream_rng_cell.py"
m={"schema":"drift-aware-bgd-pinned-upstream-rng-comparison-manifest-v1","classification":"exploratory paired backend diagnostic; cannot pass registered calibration","source_fingerprint":"6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa","upstream_commit":"275cab5dfd653d45863ba86fd547dec8d3e4f272","upstream_source_sha1":"35c83810d6a29abd9cf987e387ead5920981ef98","fixed":{"config_seed":base_manifest["fixed"]["config_seed"],"transformation_seed":base_manifest["fixed"]["transformation_seed"],"batch_size":base_manifest["fixed"]["batch_size"],"mc_samples":base_manifest["fixed"]["mc_samples"],"mean_eta":base_manifest["fixed"]["mean_eta"],"std_init":base_manifest["fixed"]["std_init"],"detector_enabled":False,"diffusion":"none","initialization_seed":9707,"posterior_rng_seed":9707},"paired_adapter_manifest":str(base.relative_to(ROOT)),"worker":str(worker.relative_to(ROOT)),"worker_sha256":hashlib.sha256(worker.read_bytes()).hexdigest(),"cells":cells,"resource_admission":{"per_job_admission_estimate_mib":1250,"reserved_free_headroom_mib":1500,"criterion":"VRAM only; refill when free VRAM permits"},"state":"planned"}
out=ROOT/"results/research_recovery/calibration_pinned_upstream_rng_comparison_manifest_20261124.json"
out.write_text(json.dumps(m,indent=2)+"\n")
print(json.dumps({"manifest":str(out.relative_to(ROOT)),"jobs":len(cells),"worker_sha256":m["worker_sha256"],"cells":[{k:c[k] for k in ("training_seed","adapter_reference","output_dir")} for c in cells]},indent=2))
if __name__=="__main__":pass
