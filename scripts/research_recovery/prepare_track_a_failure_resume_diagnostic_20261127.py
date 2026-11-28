#!/usr/bin/env python3
"""Prepare an isolated resume diagnostic for terminal Track A task 45."""
import hashlib,json,pathlib,runpy,shutil,socket,torch
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.scientific_identity import scientific_condition_id,stochastic_run_id,execution_artifact_id
ROOT=pathlib.Path("/home/anurag24092/Projects/Drift-Aware-BGD")
BASE=ROOT/"results/research_recovery"
TASK=45
ARCHIVE=BASE/f"track_a_terminal_failures_preserved_20261127_v1/task_{TASK:04d}/output"
ARCHIVE_MANIFEST=BASE/"track_a_terminal_failures_preserved_20261127_v1_manifest.json"
CONTROLLER=ROOT/"scripts/research_recovery/resume_track_a_threadcap_handoff_20261126_v2.py"
OUT_REL=f"results/original_bgd_balanced_reference/retries/track_a_diagnostic_task{TASK:04d}_resume_v1"
OUT=ROOT/OUT_REL
PLAN=BASE/f"track_a_diag_task{TASK:04d}_resume_v1.jsonl"
META=BASE/f"track_a_diag_task{TASK:04d}_resume_v1_manifest.json"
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
  if not p.is_file() or p.stat().st_size!=f["bytes"] or sha(p)!=f["sha256"]:raise RuntimeError("Archive checksum mismatch")
 inv=runpy.run_path(str(CONTROLLER))["inventory"]()
 meta,tasks=inv[0],inv[1]
 qrow=tasks[TASK];source=ROOT/qrow["source_plan"]
 rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
 parent=rows[qrow["source_index"]]
 if parent["job_id"]!=qrow["job_id"]:raise RuntimeError("Parent identity mismatch")
 cfg=dict(parent["config"]);oldcfg=RunConfig.from_dict(cfg);olddigest=oldcfg.digest()
 OUT.mkdir(parents=True)
 for p in ARCHIVE.iterdir():
  if p.is_symlink():raise RuntimeError("Unexpected symlink")
  if p.is_file():shutil.copy2(p,OUT/p.name)
 state=torch.load(OUT/"training_checkpoint.pt",map_location="cpu",weights_only=False)
 cursor=int(state["stream"]["cursor"])
 if state["config_digest"]!=olddigest:raise RuntimeError("Checkpoint config digest mismatch")
 cfg["output_dir"]=OUT_REL;newcfg=RunConfig.from_dict(cfg);newdigest=newcfg.digest()
 manifest=json.loads((OUT/"manifest.json").read_text());manifest["config"]=cfg;manifest["config_digest"]=newdigest
 state["config_digest"]=newdigest
 if state.get("scientific_condition_id")!=scientific_condition_id(newcfg):raise RuntimeError("Condition identity changed")
 if state.get("stochastic_run_id")!=stochastic_run_id(newcfg):raise RuntimeError("Stochastic identity changed")
 expected=execution_artifact_id(newcfg,code_fingerprint=manifest["code_fingerprint"],
  evaluation_split=manifest["evaluation_split"],dataset_fingerprints=manifest["dataset_fingerprints"],
  resolved_device=newcfg.device)
 if state.get("execution_artifact_id")!=expected:raise RuntimeError("Execution identity changed")
 (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 torch.save(state,OUT/"training_checkpoint.pt")
 row={"config":cfg,"job_id":newdigest[:16]}
 PLAN.write_text(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")
 m={"purpose":"resume diagnostic from preserved terminal checkpoint; output_dir is the only changed config field; no optimizer or source changes","task":TASK,"source_index":qrow["source_index"],"source_plan":qrow["source_plan"],"source_plan_sha256":sha(source),"parent_job_id":qrow["job_id"],"parent_output_dir":qrow["output_dir"],"source_checkpoint_cursor":cursor,"original_config_digest":olddigest,"diagnostic_config_digest":newdigest,"diagnostic_output_dir":OUT_REL,"source_checkpoint_sha256":sha(ARCHIVE/"training_checkpoint.pt"),"diagnostic_checkpoint_sha256":sha(OUT/"training_checkpoint.pt"),"archive_manifest_sha256":sha(ARCHIVE_MANIFEST),"diagnostic_plan":str(PLAN.relative_to(ROOT)),"diagnostic_plan_sha256":sha(PLAN),"stochastic_run_id":state["stochastic_run_id"],"execution_artifact_id":state["execution_artifact_id"],"code_fingerprint":manifest["code_fingerprint"]}
 META.write_text(json.dumps(m,indent=2,sort_keys=True)+"\n")
 print(json.dumps(m,indent=2))
if __name__=="__main__":main()
