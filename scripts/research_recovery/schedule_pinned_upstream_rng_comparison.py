#!/usr/bin/env python3
"""Launch every paired pinned-upstream cell that fits the free GPU VRAM."""
import json,subprocess,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MP=ROOT/"results/research_recovery/calibration_pinned_upstream_rng_comparison_manifest_20261124.json"
LOG=ROOT/"results/research_recovery/calibration_diagnostics/pinned_upstream_rng_scheduler_rerun1_20261124.jsonl"
PY=ROOT/".venv/bin/python";WORKER=ROOT/"scripts/research_recovery/run_pinned_upstream_rng_cell.py"
def free_mib():
 out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()
 if len(out)!=1:raise RuntimeError("expected one GPU")
 return int(out[0])
def event(**x):
 with LOG.open("a") as f:f.write(json.dumps({"time":time.time(),**x})+"\n");f.flush()
def main():
 m=json.loads(MP.read_text())
 if hashlib.sha256(WORKER.read_bytes()).hexdigest()!=m["worker_sha256"]:raise RuntimeError("worker hash mismatch")
 if LOG.exists():raise SystemExit("refusing overwrite scheduler log")
 for c in m["cells"]:
  if (ROOT/c["status_json"]).exists() or (ROOT/c["output_dir"]).exists():raise RuntimeError("output exists; refusing overwrite: "+c["output_dir"])
 queue=list(range(len(m["cells"])));running={};done=[];per=m["resource_admission"]["per_job_admission_estimate_mib"];reserve=m["resource_admission"]["reserved_free_headroom_mib"]
 event(action="start",queued=len(queue),free_mib=free_mib(),per_job_estimate_mib=per,reserved_headroom_mib=reserve,admission="VRAM only")
 while queue or running:
  launched=False
  while queue:
   free=free_mib()
   if free<per+reserve:break
   i=queue.pop(0);c=m["cells"][i];log=ROOT/"results/research_recovery/calibration_diagnostics"/f"pinned_upstream_rng_cell_{c['training_seed']}.log"
   with log.open("w") as f:p=subprocess.Popen([str(PY),str(WORKER),str(MP.relative_to(ROOT)),str(i)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   running[p.pid]=(p,i);event(action="launch",index=i,pid=p.pid,training_seed=c["training_seed"],free_before_mib=free,log=str(log.relative_to(ROOT)))
   time.sleep(2);event(action="admission_snapshot",index=i,pid=p.pid,free_mib=free_mib());launched=True
  for pid,(p,i) in list(running.items()):
   rc=p.poll()
   if rc is not None:
    del running[pid];done.append((i,rc));event(action="finish",index=i,pid=pid,exit_code=rc,free_mib=free_mib())
  if running and not launched:time.sleep(2)
  elif queue and not running:time.sleep(2)
 event(action="terminal",done=len(done),queue_left=len(queue),launcher_errors=sum(rc!=0 for _,rc in done),free_mib=free_mib())
 print(json.dumps({"done":len(done),"launcher_errors":sum(rc!=0 for _,rc in done),"free_mib":free_mib()}))
if __name__=="__main__":main()
