#!/usr/bin/env python3
"""Create a provenance-linked, isolated resume diagnostic from task 243's preserved cursor-4000 checkpoint."""
import hashlib,json,pathlib,shutil,socket,torch
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.scientific_identity import scientific_condition_id,stochastic_run_id,execution_artifact_id
ROOT=pathlib.Path("/home/anurag24092/Projects/Drift-Aware-BGD")
BASE=ROOT/"results/research_recovery"
ARCHIVE_MANIFEST=BASE/"track_a_terminal_failures_preserved_20261127_v1_manifest.json"
PARENT_PLAN=BASE/"track_a_vram_process_initialized_queue_plan_20261124_v3.jsonl"
SOURCE_INDEX=269
TASK=243
SRC=BASE/"track_a_terminal_failures_preserved_20261127_v1/task_0243/output"
OUT_REL="results/original_bgd_balanced_reference/retries/track_a_diagnostic_task243_resume_v2"
OUT=ROOT/OUT_REL
PLAN=BASE/"track_a_diag_task243_resume_v2.jsonl"
META=BASE/"track_a_diag_task243_resume_v2_manifest.json"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def main():
 if socket.gethostname()!="MtechDEServer1":raise RuntimeError("Wrong host")
 if OUT.exists() or PLAN.exists() or META.exists():raise FileExistsError("Diagnostic artifacts already exist")
 am=json.loads(ARCHIVE_MANIFEST.read_text())
 for f in am["files"]:
  p=ROOT/f["archive"]
  if not p.is_file() or p.stat().st_size!=f["bytes"] or sha(p)!=f["sha256"]:raise RuntimeError("Preserved archive hash mismatch")
 rows=[json.loads(x) for x in PARENT_PLAN.read_text().splitlines() if x.strip()]
 original=rows[SOURCE_INDEX]
 if original["job_id"]!="685d438355688d3d":raise RuntimeError("Unexpected parent job")
 cfg=dict(original["config"]);oldcfg=RunConfig.from_dict(cfg)
 olddigest=oldcfg.digest()
 if cfg["output_dir"]!="results/original_bgd_balanced_reference/studies/switch_frequency/K4-R0/none/seed_9709":raise RuntimeError("Parent config path mismatch")
 OUT.mkdir(parents=True)
 for p in SRC.iterdir():
  if p.is_symlink():raise RuntimeError("Unexpected symlink in archived output")
  if p.is_file():shutil.copy2(p,OUT/p.name)
 state=torch.load(OUT/"training_checkpoint.pt",map_location="cpu",weights_only=False)
 if int(state["stream"]["cursor"])!=4000 or state["config_digest"]!=olddigest:raise RuntimeError("Checkpoint cursor/config mismatch")
 cfg["output_dir"]=OUT_REL;newcfg=RunConfig.from_dict(cfg);newdigest=newcfg.digest()
 cfg_changed={k for k in original["config"] if original["config"][k]!=cfg[k]}
 if cfg_changed!={"output_dir"}:raise RuntimeError("Scientific configuration changed")
 manifest=json.loads((OUT/"manifest.json").read_text())
 manifest["config"]=cfg;manifest["config_digest"]=newdigest
 state["config_digest"]=newdigest
 if state.get("scientific_condition_id")!=scientific_condition_id(newcfg):raise RuntimeError("Condition identity changed")
 if state.get("stochastic_run_id")!=stochastic_run_id(newcfg):raise RuntimeError("Stochastic identity changed")
 # The execution artifact identity excludes output placement; validate using preserved evidence.
 expected=execution_artifact_id(newcfg,code_fingerprint=manifest["code_fingerprint"],
  evaluation_split=manifest["evaluation_split"],dataset_fingerprints=manifest["dataset_fingerprints"],
  resolved_device=RunConfig.from_dict(manifest["config"]).device)
 if state.get("execution_artifact_id")!=expected:raise RuntimeError("Execution artifact identity changed")
 (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 torch.save(state,OUT/"training_checkpoint.pt")
 row={"config":cfg,"job_id":newdigest[:16]}
 PLAN.write_text(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")
 meta={"purpose":"isolated diagnostic resume from preserved Track A task 243 checkpoint cursor 4000; output_dir is the only configuration change; no source-code or scientific config change","source_task":TASK,"source_index":SOURCE_INDEX,"parent_plan_sha256":sha(PARENT_PLAN),"parent_job_id":original["job_id"],"original_config_digest":olddigest,"diagnostic_config_digest":newdigest,"changed_config_fields":sorted(cfg_changed),"parent_output_dir":original["config"]["output_dir"],"terminal_failure_archive_manifest_sha256":sha(ARCHIVE_MANIFEST),"source_checkpoint_cursor":4000,"source_checkpoint_sha256_before_rewrite":sha(SRC/"training_checkpoint.pt"),"diagnostic_checkpoint_sha256":sha(OUT/"training_checkpoint.pt"),"diagnostic_plan":str(PLAN.relative_to(ROOT)),"diagnostic_plan_sha256":sha(PLAN),"diagnostic_output_dir":OUT_REL,"code_fingerprint":manifest["code_fingerprint"],"source_stochastic_run_id":state["stochastic_run_id"],"source_execution_artifact_id":state["execution_artifact_id"],"source_manifest_sha256":sha(OUT/"manifest.json")}
 META.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
 print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
