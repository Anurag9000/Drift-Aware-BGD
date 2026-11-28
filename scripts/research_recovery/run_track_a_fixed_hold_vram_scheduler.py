#!/usr/bin/env python3
"""Dynamic VRAM-admitted dispatcher for the frozen Track A BGD plan."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
PLAN=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_plan_20261124.jsonl"
DATA=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_data_20261124.json"
SCHEDULES=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_schedules_20261124.json"
MANIFEST=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_manifest_20261124.json"
EVENTS=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_scheduler_20261124.jsonl"
LOGDIR=ROOT/"results/research_recovery/track_a_fixed_hold_original_bgd_logs"
PER_JOB_MIB=1000
RESERVE_MIB=1500
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc(): return datetime.now(timezone.utc).isoformat()
def free_mib():
    lines=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(lines)!=1: raise RuntimeError("expected exactly one physical CUDA GPU")
    return int(lines[0])
def event(**fields):
    with EVENTS.open("a") as f:
        f.write(json.dumps({"time":time.time(),"utc":utc(),**fields},sort_keys=True)+"\n")
        f.flush(); os.fsync(f.fileno())
def prepare():
    for p in (MANIFEST,EVENTS):
        if p.exists(): raise SystemExit("refusing overwrite: "+str(p))
    rows=[json.loads(line) for line in PLAN.read_text().splitlines() if line.strip()]
    if len(rows)!=25: raise SystemExit("frozen plan must contain exactly 25 jobs")
    cells=[]
    outputs=set()
    for i,row in enumerate(rows):
        cfg=row["config"]; out=(ROOT/cfg["output_dir"]).resolve()
        if out in outputs: raise SystemExit("duplicate output: "+str(out))
        outputs.add(out)
        if out.exists(): raise SystemExit("refusing existing output: "+str(out))
        if cfg["bgd"]["backend"]!="original" or cfg["bgd"]["gradient_reduction"]!="sum":
            raise SystemExit("job is not source-original summed-loss BGD")
        if cfg["diffusion"]["mode"]!="none" or cfg["detector"]["enabled"]:
            raise SystemExit("Track A baseline must have diffusion and detector disabled")
        if cfg["stream"]["scenario"]!="fixed_hold" or cfg["stream"]["batch_size"]!=128:
            raise SystemExit("unexpected stream protocol")
        cells.append({"index":i,"job_id":row["job_id"],"output_dir":cfg["output_dir"],
                      "seed":cfg["seed"],"rate":cfg["stream"]["transition_steps"],
                      "total_steps":cfg["stream"]["total_steps"]})
    d={"schema":"drift-aware-bgd-track-a-fixed-hold-original-bgd-v1","created_utc":utc(),
       "classification":"Track A baseline-only exploratory characterization; not the gated VG-BGD primary",
       "plan":str(PLAN.relative_to(ROOT)),"plan_sha256":sha(PLAN),
       "data_receipt":str(DATA.relative_to(ROOT)),"data_receipt_sha256":sha(DATA),
       "schedule_receipt":str(SCHEDULES.relative_to(ROOT)),"schedule_receipt_sha256":sha(SCHEDULES),
       "source_fingerprint":__import__("drift_aware_bgd.provenance",fromlist=["source_fingerprint"]).source_fingerprint(),
       "scheduler_script":str(SCRIPT.relative_to(ROOT)),"scheduler_script_sha256":sha(SCRIPT),
       "device":"single Tesla V100 physical GPU 0","admission":"live VRAM only; launches while free MiB >= per-job estimate + reserved headroom; refills finished slots",
       "resource_admission":{"per_job_estimate_mib":PER_JOB_MIB,"reserved_free_headroom_mib":RESERVE_MIB},
       "design":{"study":"fixed_hold","rates":[0,50,200,800,3200],"seeds":[9706,9707,9708,9709,9710],"severity":"strong","stable_hold_steps_per_visit":4000,"total_steps_by_rate":{"0":20000,"50":20200,"200":20800,"800":23200,"3200":32800},"methods":["none"],"optimizer":"source-original BGD","batch_size":128,"gradient_reduction":"sum","mc_samples":10,"detector":"off","diffusion":"off","inference_split":"validation"},
       "interpretation_limits":["Fixed stable dwell means total horizon varies with transition duration.","Single severity and one baseline method; this does not complete the 300-job Track B primary.","Five seeds support descriptive summaries only; the exact five-seed sign-flip test cannot reach two-sided alpha 0.05.","Numerical failures are retained as outcomes; this cohort cannot pass the registered B128 calibration gate."],
       "cells":cells}
    MANIFEST.write_text(json.dumps(d,indent=2)+"\n")
    LOGDIR.mkdir(parents=True,exist_ok=True)
    print(json.dumps({"manifest":str(MANIFEST.relative_to(ROOT)),"jobs":len(cells),
                      "plan_sha256":d["plan_sha256"],"outputs_clear":True},indent=2))
def schedule():
    m=json.loads(MANIFEST.read_text())
    if sha(PLAN)!=m["plan_sha256"] or sha(SCRIPT)!=m["scheduler_script_sha256"]:
        raise SystemExit("frozen plan or scheduler hash changed")
    if sha(DATA)!=m["data_receipt_sha256"] or sha(SCHEDULES)!=m["schedule_receipt_sha256"]:
        raise SystemExit("prepared dataset/schedule receipt changed")
    if EVENTS.exists(): raise SystemExit("refusing existing event log")
    queue=list(range(len(m["cells"]))); running={}; finished=[]
    event(action="start",queued=len(queue),free_mib=free_mib(),per_job_estimate_mib=PER_JOB_MIB,
          reserved_headroom_mib=RESERVE_MIB,admission="VRAM only")
    while queue or running:
        launched=False
        while queue:
            f=free_mib()
            if f < PER_JOB_MIB+RESERVE_MIB: break
            i=queue.pop(0); c=m["cells"][i]
            log=LOGDIR/f"job_{i:02d}_rate{c['rate']}_seed{c['seed']}.log"
            if log.exists(): raise RuntimeError("refusing existing worker log "+str(log))
            cmd=[str(ROOT/".venv/bin/python"),"-u","-m","drift_aware_bgd","run-plan",
                 "--plan-path",str(PLAN.relative_to(ROOT)),"--job-index",str(i),
                 "--data-root","data","--no-download","--eval-split","validation"]
            env=os.environ.copy(); env["CUDA_VISIBLE_DEVICES"]="0"
            with log.open("x") as out:
                p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            running[p.pid]=(p,i)
            event(action="launch",index=i,pid=p.pid,rate=c["rate"],seed=c["seed"],
                  free_before_mib=f,log=str(log.relative_to(ROOT)))
            time.sleep(2)
            event(action="admission_snapshot",index=i,pid=p.pid,free_mib=free_mib())
            launched=True
        for pid,(p,i) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                del running[pid]; finished.append((i,rc))
                event(action="finish",index=i,pid=pid,returncode=rc,free_mib=free_mib())
        if running and not launched: time.sleep(2)
        elif queue and not running: time.sleep(2)
    terminal={"action":"terminal","done":len(finished),"queue_left":len(queue),
              "launcher_errors":sum(rc!=0 for _,rc in finished),"free_mib":free_mib()}
    event(**terminal)
    print(json.dumps(terminal,indent=2))
if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in {"prepare","schedule"}:
        raise SystemExit("usage: run_track_a_fixed_hold_vram_scheduler.py {prepare|schedule}")
    prepare() if sys.argv[1]=="prepare" else schedule()
