#!/usr/bin/env python3
"""Dynamic VRAM-admitted dispatcher for Track A ramp-shape and switch-frequency studies."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
PLAN=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_plan_20261124.jsonl"
DATA=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_data_20261124.json"
SCHEDULES=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_schedules_20261124.json"
MANIFEST=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_manifest_20261124.json"
EVENTS=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_scheduler_20261124.jsonl"
LOGDIR=ROOT/"results/research_recovery/track_a_ramp_switch_original_bgd_logs"
PER_JOB_MIB=1000
RESERVE_MIB=1500
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def free_mib():
    lines=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(lines)!=1:raise RuntimeError("expected exactly one physical CUDA GPU")
    return int(lines[0])
def event(**x):
    with EVENTS.open("a") as f:
        f.write(json.dumps({"time":time.time(),"utc":utc(),**x},sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())
def prepare():
    for p in (MANIFEST,EVENTS):
        if p.exists():raise SystemExit("refusing overwrite "+str(p))
    rows=[json.loads(s) for s in PLAN.read_text().splitlines() if s.strip()]
    if len(rows)!=105:raise SystemExit("expected exactly 105 jobs")
    cells=[];outs=set();counts={}
    for i,r in enumerate(rows):
        c=r["config"];s=c["stream"];out=(ROOT/c["output_dir"]).resolve()
        if out in outs or out.exists():raise SystemExit("duplicate/existing output "+str(out))
        outs.add(out)
        if c["bgd"]["backend"]!="original" or c["bgd"]["gradient_reduction"]!="sum" or c["diffusion"]["mode"]!="none" or c["detector"]["enabled"]:
            raise SystemExit("unexpected Track A baseline method")
        if s["scenario"] not in {"balanced","rapid_switch"} or s["batch_size"]!=128 or s["total_steps"]!=20000:
            raise SystemExit("unexpected Track A horizon/protocol")
        counts[s["scenario"]]=counts.get(s["scenario"],0)+1
        cells.append({"index":i,"job_id":r["job_id"],"output_dir":c["output_dir"],"scenario":s["scenario"],"seed":c["seed"],"rate":s["transition_steps"],"severity":s["severity"],"total_steps":s["total_steps"]})
    if counts!={"balanced":45,"rapid_switch":60}:raise SystemExit("study counts mismatch "+str(counts))
    m={"schema":"drift-aware-bgd-track-a-ramp-switch-v1","created_utc":utc(),
       "classification":"Track A source-original BGD dynamics; ramp and switch-frequency strata; not gated primary",
       "plan":str(PLAN.relative_to(ROOT)),"plan_sha256":sha(PLAN),
       "data_receipt":str(DATA.relative_to(ROOT)),"data_receipt_sha256":sha(DATA),
       "schedule_receipt":str(SCHEDULES.relative_to(ROOT)),"schedule_receipt_sha256":sha(SCHEDULES),
       "source_fingerprint":__import__("drift_aware_bgd.provenance",fromlist=["source_fingerprint"]).source_fingerprint(),
       "scheduler_script":str(SCRIPT.relative_to(ROOT)),"scheduler_script_sha256":sha(SCRIPT),
       "admission":"live V100 VRAM only; refill; no fixed worker cap",
       "resource_admission":{"per_job_estimate_mib":PER_JOB_MIB,"reserved_free_headroom_mib":RESERVE_MIB},
       "design":{"ramp_shapes":{"jobs":45,"rates":[50,200,800],"ramps":["linear","cosine","power"],"seeds":[9706,9707,9708,9709,9710]},"switch_frequency":{"jobs":60,"switch_counts":[2,4,8,16],"transition_steps":[0,50,200],"seeds":[9706,9707,9708,9709,9710],"dwell_confounding":"switch count and dwell necessarily covary at a fixed 20000-step horizon"},"methods":["none"],"optimizer":"source-original BGD","batch_size":128,"gradient_reduction":"sum","mc_samples":10,"detector":"off","diffusion":"off","eval_split":"validation"},
       "interpretation_limits":["Five development seeds are descriptive and do not support exact two-sided sign-flip alpha=.05.","Switch-frequency comparisons have explicit dwell confounding at fixed horizon.","These Track A runs do not compare diffusion mechanisms and cannot pass the Track B calibration."],"scenario_counts":counts,"cells":cells}
    MANIFEST.write_text(json.dumps(m,indent=2)+"\n");LOGDIR.mkdir(parents=True,exist_ok=True)
    print(json.dumps({"manifest":str(MANIFEST.relative_to(ROOT)),"jobs":len(cells),"scenario_counts":counts,"outputs_clear":True},indent=2))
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
            i=q.pop(0);c=m["cells"][i];log=LOGDIR/f"job_{i:03d}_{c['scenario']}_seed{c['seed']}_rate{c['rate']}.log"
            if log.exists():raise RuntimeError("refusing existing worker log "+str(log))
            cmd=[str(ROOT/".venv/bin/python"),"-u","-m","drift_aware_bgd","run-plan","--plan-path",str(PLAN.relative_to(ROOT)),"--job-index",str(i),"--data-root","data","--no-download","--eval-split","validation"]
            env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="0"
            with log.open("x") as fobj:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fobj,stderr=subprocess.STDOUT)
            running[p.pid]=(p,i);event(action="launch",index=i,pid=p.pid,scenario=c["scenario"],seed=c["seed"],rate=c["rate"],free_before_mib=f,log=str(log.relative_to(ROOT)))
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
    if len(sys.argv)!=2 or sys.argv[1] not in {"prepare","schedule"}:raise SystemExit("usage: run_track_a_ramp_switch_vram_scheduler.py {prepare|schedule}")
    prepare() if sys.argv[1]=="prepare" else schedule()
