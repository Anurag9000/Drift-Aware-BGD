#!/usr/bin/env python3
"""Dynamic VRAM-admitted dispatcher for remaining Track A rate x severity baseline cells."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
PLAN=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_plan_20261124.jsonl"
DATA=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_data_20261124.json"
SCHEDULES=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_schedules_20261124.json"
MANIFEST=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_manifest_20261124.json"
EVENTS=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_scheduler_20261124.jsonl"
LOGDIR=ROOT/"results/research_recovery/track_a_balanced_rate_severity_remaining_logs"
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
    if len(rows)!=60:raise SystemExit("expected exactly 60 jobs")
    cells=[];outs=set();counts={}
    for i,r in enumerate(rows):
        c=r["config"];s=c["stream"];out=(ROOT/c["output_dir"]).resolve()
        if out in outs or out.exists():raise SystemExit("duplicate/existing output "+str(out))
        outs.add(out)
        if c["bgd"]["backend"]!="original" or c["bgd"]["gradient_reduction"]!="sum" or c["diffusion"]["mode"]!="none" or c["detector"]["enabled"]:
            raise SystemExit("unexpected method in Track A baseline")
        if s["scenario"]!="balanced" or s["total_steps"]!=20000 or s["batch_size"]!=128:
            raise SystemExit("unexpected balanced schedule")
        if s["transition_steps"] not in {0,50,200,800,3200} or s["severity"] not in {"mild","medium","strong"}:
            raise SystemExit("unexpected rate/severity level")
        key=f"{s['severity']}-R{s['transition_steps']}";counts[key]=counts.get(key,0)+1
        cells.append({"index":i,"job_id":r["job_id"],"output_dir":c["output_dir"],"seed":c["seed"],"rate":s["transition_steps"],"severity":s["severity"],"total_steps":s["total_steps"]})
    if sorted(counts.values()).count(5)!=12 or len(counts)!=12:raise SystemExit("expected twelve complete 5-seed condition cells")
    m={"schema":"drift-aware-bgd-track-a-balanced-rate-severity-v1","created_utc":utc(),
       "classification":"Track A original-BGD rate/magnitude characterization; separate from gated primary",
       "plan":str(PLAN.relative_to(ROOT)),"plan_sha256":sha(PLAN),
       "data_receipt":str(DATA.relative_to(ROOT)),"data_receipt_sha256":sha(DATA),
       "schedule_receipt":str(SCHEDULES.relative_to(ROOT)),"schedule_receipt_sha256":sha(SCHEDULES),
       "source_fingerprint":__import__("drift_aware_bgd.provenance",fromlist=["source_fingerprint"]).source_fingerprint(),
       "scheduler_script":str(SCRIPT.relative_to(ROOT)),"scheduler_script_sha256":sha(SCRIPT),
       "admission":"live V100 VRAM only; dynamically refills; no fixed worker cap",
       "resource_admission":{"per_job_estimate_mib":PER_JOB_MIB,"reserved_free_headroom_mib":RESERVE_MIB},
       "design":{"rates":[0,50,200,800,3200],"severities":["mild","medium","strong"],"seeds":[9706,9707,9708,9709,9710],"omitted_already_planned_cells":[f"strong-R{r}" for r in (0,200,3200)],"methods":["none"],"optimizer":"source-original BGD","batch_size":128,"gradient_reduction":"sum","mc_samples":10,"horizon_steps":20000,"balanced_equal_exposure":True,"detector":"off","diffusion":"off","eval_split":"validation"},
       "interpretation_limits":["Fifteen strong-severity R=0/200/3200 cells are executing under the separate balanced baseline plan; this plan supplies the other 60 cells.","Development-seed five-pair exact sign-flip inference cannot reach two-sided alpha 0.05.","Baseline characterization does not compare diffusion mechanisms and cannot pass Track B calibration."],
       "condition_counts":counts,"cells":cells}
    MANIFEST.write_text(json.dumps(m,indent=2)+"\n");LOGDIR.mkdir(parents=True,exist_ok=True)
    print(json.dumps({"manifest":str(MANIFEST.relative_to(ROOT)),"jobs":len(cells),"conditions":len(counts),"outputs_clear":True},indent=2))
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
            i=q.pop(0);c=m["cells"][i];log=LOGDIR/f"job_{i:03d}_severity-{c['severity']}_rate-{c['rate']}_seed-{c['seed']}.log"
            if log.exists():raise RuntimeError("refusing existing log "+str(log))
            cmd=[str(ROOT/".venv/bin/python"),"-u","-m","drift_aware_bgd","run-plan","--plan-path",str(PLAN.relative_to(ROOT)),"--job-index",str(i),"--data-root","data","--no-download","--eval-split","validation"]
            env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="0"
            with log.open("x") as fobj:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fobj,stderr=subprocess.STDOUT)
            running[p.pid]=(p,i);event(action="launch",index=i,pid=p.pid,rate=c["rate"],severity=c["severity"],seed=c["seed"],free_before_mib=f,log=str(log.relative_to(ROOT)))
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
    if len(sys.argv)!=2 or sys.argv[1] not in {"prepare","schedule"}:raise SystemExit("usage: run_track_a_balanced_rate_severity_vram_scheduler.py {prepare|schedule}")
    prepare() if sys.argv[1]=="prepare" else schedule()
