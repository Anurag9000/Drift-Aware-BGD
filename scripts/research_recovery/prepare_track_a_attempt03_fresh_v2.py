#!/usr/bin/env python3
"""Prepare fresh-path replays for Track A failures caused by incomplete output directories."""
import hashlib,json,pathlib,runpy,socket
from drift_aware_bgd.config import RunConfig
ROOT=pathlib.Path("/home/anurag24092/Projects/Drift-Aware-BGD")
BASE=ROOT/"results/research_recovery"
QUEUE=BASE/"track_a_threadcap_handoff_scheduler_20261126_v2.jsonl"
QUEUE_PLAN=BASE/"track_a_resume_queue_plan_20261126_v1.jsonl"
NOCP_MANIFEST=BASE/"track_a_no_checkpoint_retry_manifest_20261127_v1.json"
NOCP_EVENTS=BASE/"track_a_no_checkpoint_retry_scheduler_20261127_v1.jsonl"
ARCHIVE_MANIFEST=BASE/"track_a_terminal_failures_preserved_20261127_v1_manifest.json"
OUT_PLAN=BASE/"track_a_attempt03_fresh_v2_plan.jsonl"
OUT_MANIFEST=BASE/"track_a_attempt03_fresh_v2_manifest.json"
CONTROLLER=ROOT/"scripts/research_recovery/resume_track_a_threadcap_handoff_20261126_v2.py"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if socket.gethostname()!="MtechDEServer1": raise RuntimeError("Wrong host")
 if OUT_PLAN.exists() or OUT_MANIFEST.exists(): raise FileExistsError("Refusing to overwrite retry artifacts")
 if not ARCHIVE_MANIFEST.is_file(): raise RuntimeError("Terminal-failure archive not verified")
 archive=json.loads(ARCHIVE_MANIFEST.read_text())
 for f in archive["files"]:
  p=ROOT/f["archive"]
  if not p.is_file() or p.stat().st_size!=f["bytes"] or sha(p)!=f["sha256"]:
   raise RuntimeError("Archive checksum/size mismatch: "+str(p))
 rows=[json.loads(x) for x in QUEUE_PLAN.read_text().splitlines() if x.strip()]
 prior=json.loads(NOCP_MANIFEST.read_text())
 prior_ids={int(x["parent_task"]) for x in prior["rows"]}
 prior_events=[json.loads(x) for x in NOCP_EVENTS.read_text().splitlines() if x.strip()]
 prior_terminal=[x for x in prior_events if x.get("action")=="terminal"]
 if len(prior_terminal)!=1 or prior_terminal[0].get("finished")!=20 or prior_terminal[0].get("successful")!=0:
  raise RuntimeError("Earlier 20-row fresh-path retry terminal state changed")
 d=runpy.run_path(str(CONTROLLER))
 meta,tasks,old,v1,success,fail,active,todo=d["inventory"]()
 if active or len(success)!=215 or len(todo)!=55: raise RuntimeError("Primary queue changed since terminal audit")
 events=d["readrows"](d["EVENTS"])
 last={}
 for x in events:
  if x.get("action")=="finish":last[int(x["task"])]=x
 selected=[]
 for ti,event in sorted(last.items()):
  if event.get("classification")=="success": continue
  p=ROOT/event.get("log","")
  if not p.is_file(): continue
  lines=p.read_text(errors="replace").splitlines()
  if not any(line.startswith("RuntimeError: Interrupted job without checkpoint:") for line in lines): continue
  if ti in prior_ids: continue
  selected.append((ti,event))
 if len(selected)!=22: raise RuntimeError(f"Expected 22 not-yet-replayed checkpointless failures, found {len(selected)}")
 outrows=[]; records=[]; seen=set()
 for ti,event in selected:
  qrow=tasks[ti]; source=ROOT/qrow["source_plan"]
  source_rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()]
  cfg=dict(source_rows[qrow["source_index"]]["config"])
  if source_rows[qrow["source_index"]]["job_id"]!=qrow["job_id"]: raise RuntimeError("Parent job identity mismatch")
  parent_cfg=RunConfig.from_dict(cfg)
  if parent_cfg.digest()[:16]!=qrow["job_id"]: raise RuntimeError("Parent config digest mismatch")
  dest=f"results/original_bgd_balanced_reference/retries/track_a_attempt03_fresh_v2/task_{ti:04d}_source_{qrow['source_index']}"
  if (ROOT/dest).exists(): raise FileExistsError("Fresh output already exists: "+dest)
  cfg["output_dir"]=dest
  job_id=RunConfig.from_dict(cfg).digest()[:16]
  outrows.append({"config":cfg,"job_id":job_id})
  records.append({"retry_index":len(records),"parent_task":ti,"parent_job_id":qrow["job_id"],
   "parent_source_plan":qrow["source_plan"],"parent_source_index":qrow["source_index"],
   "parent_output_dir":qrow["output_dir"],"prior_failure_classification":event.get("classification"),
   "prior_failure_log":event.get("log"),"final_event_utc":event.get("utc"),
   "fresh_output_dir":dest,"fresh_job_id":job_id,"only_config_field_changed":"output_dir",
   "attempt03_prior_snapshot_task_dir":str((ROOT/"results/research_recovery/track_a_terminal_failures_preserved_20261127_v1"/f"task_{ti:04d}").relative_to(ROOT))})
 OUT_PLAN.write_text("".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in outrows))
 manifest={"host":socket.gethostname(),"purpose":"additional fresh-path replay, one row per failed Track A job whose prior retry was blocked by an existing partial manifest without a checkpoint","frozen_queue_plan_sha256":meta["task_plan_sha256"],"scheduler_sha256":sha(QUEUE),"terminal_failure_archive_manifest_sha256":sha(ARCHIVE_MANIFEST),"prior_20_retry_manifest_sha256":sha(NOCP_MANIFEST),"prior_20_retry_terminal":prior_terminal[0],"parent_task_ids":[x[0] for x in selected],"plan":str(OUT_PLAN.relative_to(ROOT)),"plan_sha256":sha(OUT_PLAN),"rows":records}
 OUT_MANIFEST.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 print(json.dumps({"plan":str(OUT_PLAN),"plan_sha256":sha(OUT_PLAN),"manifest":str(OUT_MANIFEST),"manifest_sha256":sha(OUT_MANIFEST),"rows":len(records),"parent_tasks":[x[0] for x in selected]},indent=2))
if __name__=="__main__":main()
