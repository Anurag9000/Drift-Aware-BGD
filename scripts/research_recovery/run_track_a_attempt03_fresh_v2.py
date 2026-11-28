#!/usr/bin/env python3
"""VRAM-admitted fresh-path Track A attempt-03 replay scheduler."""
from __future__ import annotations
import collections,hashlib,json,os,pathlib,subprocess,sys,time
from datetime import datetime,timezone
from drift_aware_bgd.config import RunConfig
ROOT=pathlib.Path("/home/anurag24092/Projects/Drift-Aware-BGD")
BASE=ROOT/"results/research_recovery"
PLAN=BASE/"track_a_attempt03_fresh_v2_plan.jsonl"
MANIFEST=BASE/"track_a_attempt03_fresh_v2_manifest.json"
EVENTS=BASE/"track_a_attempt03_fresh_v2_scheduler.jsonl"
LOGDIR=BASE/"track_a_attempt03_fresh_v2_logs"
PER_JOB_MIB=1000
RESERVE_MIB=500
INIT_MIN_MIB=700
INIT_TIMEOUT=600
POLL_SECONDS=2

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(1<<20),b""):h.update(block)
 return h.hexdigest()
def readrows(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def free_mib():
 return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=15).strip())
def process_vram(pid):
 out=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True,timeout=15)
 for line in out.splitlines():
  p,m=[x.strip() for x in line.split(",",1)]
  if p.isdigit() and int(p)==pid:return int(m)
 return 0
def append(**fields):
 row=dict(utc=datetime.now(timezone.utc).isoformat(),time=time.time(),**fields)
 with EVENTS.open("a") as f:f.write(json.dumps(row,sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())
def validate():
 m=json.loads(MANIFEST.read_text())
 if sha(PLAN)!=m["plan_sha256"]:raise RuntimeError("Retry plan hash mismatch")
 if len(readrows(PLAN))!=22 or len(m["rows"])!=22:raise RuntimeError("Retry plan row count mismatch")
 for i,(job,link) in enumerate(zip(readrows(PLAN),m["rows"])):
  cfg=RunConfig.from_dict(job["config"])
  if job["job_id"]!=cfg.digest()[:16] or job["job_id"]!=link["fresh_job_id"]:raise RuntimeError("Retry job identity mismatch")
  if cfg.output_dir!=link["fresh_output_dir"] or cfg.output_dir==link["parent_output_dir"]:raise RuntimeError("Retry output lineage mismatch")
  if (ROOT/cfg.output_dir).exists():raise FileExistsError("Refusing existing retry output "+cfg.output_dir)
 if m["frozen_queue_plan_sha256"]!="fa28778f6d595d765302279047dfff8cd385952f6c3dd787facd28ce4fa6d0e4":raise RuntimeError("Frozen queue hash mismatch")
 return m,readrows(PLAN)
def classify(log):
 s=log.read_text(errors="replace").lower()
 if any(x in s for x in ("out of memory","cublas_status_alloc_failed","cublas_status_not_initialized")):return "resource_failure"
 if any(x in s for x in ("floatingpointerror","non-finite predictive surprise","invalid bgd posterior")):return "scientific_numerical_failure"
 return "other_failure"
def status():
 if not EVENTS.exists():print(json.dumps({"status":"not_started"}));return
 ev=readrows(EVENTS);c=collections.Counter(x["action"] for x in ev)
 print(json.dumps({"events":dict(c),"latest":ev[-1],
  "launches":[{k:x.get(k) for k in ("retry_index","task","pid","output_dir","utc")} for x in ev if x["action"]=="launch"],
  "finishes":[{k:x.get(k) for k in ("retry_index","task","classification","utc")} for x in ev if x["action"]=="finish"]},indent=2))
def run():
 if socket_host()!="MtechDEServer1":raise RuntimeError("Refusing execution outside MtechDEServer1")
 if EVENTS.exists() or LOGDIR.exists():raise RuntimeError("Retry scheduler artifacts already exist")
 manifest,jobs=validate()
 for proc in pathlib.Path("/proc").iterdir():
  if proc.name.isdigit():
   try:a=proc.joinpath("cmdline").read_bytes()
   except OSError:continue
   if b"run-plan" in a and b"track_a_vram_process_initialized_queue_plan_20261124_v3.jsonl" in a:
    raise RuntimeError("A frozen primary worker is still active")
 if free_mib()<PER_JOB_MIB+RESERVE_MIB:raise RuntimeError("Insufficient VRAM for even one admitted retry")
 LOGDIR.mkdir(parents=True,exist_ok=False);EVENTS.touch(exist_ok=False)
 env=os.environ.copy()
 env.update(CUDA_VISIBLE_DEVICES="0",OMP_NUM_THREADS="1",OMP_THREAD_LIMIT="1",
  MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
  BGD_THREADCAP_RUNTIME="one_thread_intra_inter_20261126_v1")
 pending=collections.deque(range(len(jobs)));running={}
 append(action="start",planned=len(jobs),plan_sha256=sha(PLAN),manifest_sha256=sha(MANIFEST),
  frozen_queue_sha256=manifest["frozen_queue_plan_sha256"],free_mib=free_mib(),
  per_job_admission_mib=PER_JOB_MIB,reserve_mib=RESERVE_MIB)
 while pending or running:
  for pid,item in list(running.items()):
   proc=item["proc"];rc=proc.poll()
   if rc is None:continue
   del running[pid];i=item["index"];job=jobs[i]
   out=ROOT/job["config"]["output_dir"]/"summary.json"
   complete=out.is_file() and json.loads(out.read_text()).get("status")=="completed"
   classification="success" if rc==0 and complete else classify(item["log"])
   append(action="finish",retry_index=i,task=manifest["rows"][i]["parent_task"],
    retry_job_id=job["job_id"],retry_output_dir=job["config"]["output_dir"],pid=pid,
    returncode=rc,classification=classification,summary_exists=out.is_file(),
    log=str(item["log"].relative_to(ROOT)),free_mib=free_mib())
  launched=False
  while pending and free_mib()>=PER_JOB_MIB+RESERVE_MIB:
   i=pending.popleft();job=jobs[i];link=manifest["rows"][i]
   log=LOGDIR/("task_%04d_attempt_03.log"%link["parent_task"])
   cmd=[str(ROOT/".venv/bin/python"),"-u","-m","drift_aware_bgd","run-plan",
    "--plan-path",str(PLAN.relative_to(ROOT)),"--job-index",str(i),
    "--data-root","data","--no-download","--eval-split","validation"]
   with log.open("x") as f:proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
   running[proc.pid]={"proc":proc,"index":i,"log":log}
   append(action="launch",retry_index=i,task=link["parent_task"],retry_job_id=job["job_id"],
    output_dir=job["config"]["output_dir"],pid=proc.pid,free_before_mib=free_mib(),
    attempt=3,log=str(log.relative_to(ROOT)),thread_runtime="one_thread_intra_inter_20261126_v1")
   deadline=time.monotonic()+INIT_TIMEOUT
   initialized=False
   while time.monotonic()<deadline:
    if proc.poll() is not None:break
    used=process_vram(proc.pid)
    if used>=INIT_MIN_MIB:
     append(action="process_vram_initialized",retry_index=i,task=link["parent_task"],
      pid=proc.pid,process_vram_mib=used,free_mib=free_mib());initialized=True;break
    time.sleep(1)
   if proc.poll() is None and not initialized:
    append(action="initialization_wait_exceeded",retry_index=i,task=link["parent_task"],
     pid=proc.pid,process_vram_mib=process_vram(proc.pid),free_mib=free_mib())
    break
   launched=True
  if running:time.sleep(POLL_SECONDS)
  elif pending and not launched:time.sleep(POLL_SECONDS)
 ev=readrows(EVENTS);finished=[x for x in ev if x["action"]=="finish"]
 success=sum(x["classification"]=="success" for x in finished)
 failures=[{k:x.get(k) for k in ("task","classification","log")} for x in finished if x["classification"]!="success"]
 append(action="terminal",planned=len(jobs),finished=len(finished),successful=success,
  failures=failures,waiting=len(pending),active=len(running),free_mib=free_mib())
 print(json.dumps({"planned":len(jobs),"finished":len(finished),"successful":success,
  "failed":len(failures),"waiting":len(pending),"free_mib":free_mib()},indent=2))
def socket_host():
 import socket
 return socket.gethostname()
if __name__=="__main__":
 if len(sys.argv)!=2 or sys.argv[1] not in ("run","status"):raise SystemExit("usage: run_track_a_attempt03_fresh_v2.py run|status")
 run() if sys.argv[1]=="run" else status()
