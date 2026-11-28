#!/usr/bin/env python3
"""Dynamic VRAM-admitted dispatcher for Track A recurrence/transient BGD plans."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
PLAN=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_plan_20261124.jsonl"
DATA=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_data_20261124.json"
SCHEDULES=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_schedules_20261124.json"
MANIFEST=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_manifest_20261124.json"
EVENTS=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_scheduler_20261124.jsonl"
LOGDIR=ROOT/"results/research_recovery/track_a_recurrence_transient_original_bgd_logs"
PER_JOB_MIB=1000
RESERVE_MIB=1500
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def free_mib():
    x=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(x)!=1:raise RuntimeError("expected exactly one physical CUDA GPU")
    return int(x[0])
def event(**x):
    with EVENTS.open("a") as f:
        f.write(json.dumps({"time":time.time(),"utc":utc(),**x},sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())
def prepare():
    for p in (MANIFEST,EVENTS):
        if p.exists():raise SystemExit("refusing overwrite "+str(p))
    rows=[json.loads(s) for s in PLAN.read_text().splitlines() if s.strip()]
    if len(rows)!=130:raise SystemExit("expected frozen 130-cell plan")
    cells=[];outs=set();scenarios={}
    for i,r in enumerate(rows):
        c=r["config"];s=c["stream"];out=(ROOT/c["output_dir"]).resolve()
        if out in outs or out.exists():raise SystemExit("duplicate/existing output "+str(out))
        outs.add(out)
        if c["bgd"]["backend"]!="original" or c["bgd"]["gradient_reduction"]!="sum" or c["diffusion"]["mode"]!="none" or c["detector"]["enabled"]:
            raise SystemExit("unexpected Track A method")
        if s["scenario"] not in {"custom_visits","pulse"} or s["batch_size"]!=128:
            raise SystemExit("unexpected Track A scenario or batch size")
        scenarios[s["scenario"]]=scenarios.get(s["scenario"],0)+1
        cells.append({"index":i,"job_id":r["job_id"],"output_dir":c["output_dir"],
                      "scenario":s["scenario"],"seed":c["seed"],"transition_steps":s["transition_steps"],
                      "total_steps":s["total_steps"],"severity":s["severity"]})
    if scenarios!={"custom_visits":40,"pulse":90}:raise SystemExit("study cell counts mismatch "+str(scenarios))
    m={"schema":"drift-aware-bgd-track-a-recurrence-transient-v1","created_utc":utc(),
       "classification":"Track A original-BGD dynamics characterization; separate from gated VG-BGD primary",
       "plan":str(PLAN.relative_to(ROOT)),"plan_sha256":sha(PLAN),
       "data_receipt":str(DATA.relative_to(ROOT)),"data_receipt_sha256":sha(DATA),
       "schedule_receipt":str(SCHEDULES.relative_to(ROOT)),"schedule_receipt_sha256":sha(SCHEDULES),
       "source_fingerprint":__import__("drift_aware_bgd.provenance",fromlist=["source_fingerprint"]).source_fingerprint(),
       "scheduler_script":str(SCRIPT.relative_to(ROOT)),"scheduler_script_sha256":sha(SCRIPT),
       "admission":"live V100 VRAM only; dynamic refill; no fixed worker cap",
       "resource_admission":{"per_job_estimate_mib":PER_JOB_MIB,"reserved_free_headroom_mib":RESERVE_MIB},
       "design":{"scenarios":{"recurrence":{"cells":40,"paths":["A-B-A","A-B-C-A"],"dwell_steps":[1000,2000],"transition_steps":[0,200]},"transient_recovery":{"cells":90,"pulse_steps":[10,50,200],"transition_steps":[0,50,200],"severities":["mild","strong"]}},"seeds":[9706,9707,9708,9709,9710],"methods":["none"],"optimizer":"source-original BGD","batch_size":128,"gradient_reduction":"sum","mc_samples":10,"diffusion":"off","detector":"off","eval_split":"validation"},
       "interpretation_limits":["Track A baseline characterization only; no diffusion comparator and no calibration gate effect.","Five development seeds are descriptive and do not support exact two-sided sign-flip alpha=.05.","Censored numerical failures remain outcomes; no automatic retries or threshold changes."],
       "cells":cells}
    MANIFEST.write_text(json.dumps(m,indent=2)+"\n");LOGDIR.mkdir(parents=True,exist_ok=True)
    print(json.dumps({"manifest":str(MANIFEST.relative_to(ROOT)),"jobs":len(cells),"scenarios":scenarios,"outputs_clear":True},indent=2))
def schedule():
    m=json.loads(MANIFEST.read_text())
    for p,k in ((PLAN,"plan_sha256"),(DATA,"data_receipt_sha256"),(SCHEDULES,"schedule_receipt_sha256"),(SCRIPT,"scheduler_script_sha256")):
        if sha(p)!=m[k]:raise SystemExit("frozen artifact hash mismatch: "+str(p))
    if EVENTS.exists():raise SystemExit("refusing existing event log")
    q=list(range(len(m["cells"])));running={};done=[]
    event(action="start",queued=len(q),free_mib=free_mib(),per_job_estimate_mib=PER_JOB_MIB,reserved_headroom_mib=RESERVE_MIB,admission="VRAM only")
    while q or running:
        launched=False
        while q:
            f=free_mib()
            if f<PER_JOB_MIB+RESERVE_MIB:break
            i=q.pop(0);c=m["cells"][i]
            log=LOGDIR/f"job_{i:03d}_{c['scenario']}_seed{c['seed']}.log"
            if log.exists():raise RuntimeError("refusing existing worker log "+str(log))
            cmd=[str(ROOT/".venv/bin/python"),"-u","-m","drift_aware_bgd","run-plan","--plan-path",str(PLAN.relative_to(ROOT)),"--job-index",str(i),"--data-root","data","--no-download","--eval-split","validation"]
            env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="0"
            with log.open("x") as fobj:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fobj,stderr=subprocess.STDOUT)
            running[p.pid]=(p,i);event(action="launch",index=i,pid=p.pid,scenario=c["scenario"],seed=c["seed"],transition_steps=c["transition_steps"],free_before_mib=f,log=str(log.relative_to(ROOT)))
            time.sleep(2);event(action="admission_snapshot",index=i,pid=p.pid,free_mib=free_mib());launched=True
        for pid,(p,i) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                del running[pid];done.append((i,rc));event(action="finish",index=i,pid=pid,returncode=rc,free_mib=free_mib())
        if running and not launched:time.sleep(2)
        elif q and not running:time.sleep(2)
    t={"action":"terminal","done":len(done),"queue_left":len(q),"launcher_errors":sum(rc!=0 for _,rc in done),"free_mib":free_mib()}
    event(**t);print(json.dumps(t,indent=2))
if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in {"prepare","schedule"}:raise SystemExit("usage: run_track_a_recurrence_transient_vram_scheduler.py {prepare|schedule}")
    prepare() if sys.argv[1]=="prepare" else schedule()
