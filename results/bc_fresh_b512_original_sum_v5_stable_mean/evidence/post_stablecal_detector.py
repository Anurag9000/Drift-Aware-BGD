from pathlib import Path
import hashlib, json, shutil, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[3]
RESULTS=Path(__file__).resolve().parents[1]
RUNS=RESULTS/"runs"
EVIDENCE=RESULTS/"evidence"
sys.path.insert(0,str(ROOT/"scripts"))
from bc_rerun import Campaign
c=Campaign(RESULTS,"cuda")
normalizer="s_normalizer_stable_9730"
thresholds=("s_thresh_stable_9731","s_thresh_stable_9732")
stationary_audits=("s_audit_stable_9733","s_audit_stable_9734")
all_refs=(normalizer,*thresholds,*stationary_audits)
while True:
    time.sleep(300)
    failed=[name for name in all_refs if (RUNS/name/"failure.json").exists()]
    if failed:
        raise RuntimeError("Stationary calibration run failed: "+", ".join(failed))
    done=[]
    for name in all_refs:
        p=RUNS/name/"summary.json"
        if p.is_file():
            d=json.loads(p.read_text())
            done.append(d.get("status")=="completed" and d.get("completed_steps")==20000)
        else: done.append(False)
    print("STABLECAL_STATUS",sum(done),"/",len(all_refs),flush=True)
    if all(done): break

def call(args):
    print("EXEC", " ".join(map(str,args)),flush=True)
    subprocess.run(list(map(str,args)),cwd=ROOT,check=True)
cal=EVIDENCE/"stationary_cusum_stable_20261120.json"
call([sys.executable,"-m","drift_aware_bgd","calibrate-cusum",
      "--run-dir",RUNS/normalizer,
      "--threshold-run-dir",RUNS/thresholds[0],
      "--threshold-run-dir",RUNS/thresholds[1],
      "--min-observations",500,"--target-fpr",1,
      "--output",cal,"--reuse-if-valid"])
fit=[RUNS/f"drift_fit_R{r}" for r in (0,200,3200)]
hold=[RUNS/f"drift_audit_R{r}" for r in (0,200,3200)]
rate_cal=EVIDENCE/"rate_cusum_stable_20261120.json"
drift_audit=EVIDENCE/"drift_audit_stable_20261120.json"
if drift_audit.exists(): raise RuntimeError("Stable detector audit already exists; inspect before retry")
call([sys.executable,"scripts/select_bc_detector.py",
      "--original-calibration",cal,
      "--drift-fit",*fit,"--drift-audit",*hold,
      "--output-calibration",rate_cal,"--output-audit",drift_audit,
      "--minimum-fit-recall-per-rate",0.5,
      "--minimum-audit-recall-per-rate",0.5])
stat_audit=EVIDENCE/"stationary_audit_stable_20261120.json"
call([sys.executable,"-m","drift_aware_bgd","audit-cusum",
      "--calibration",rate_cal,
      "--run-dir",RUNS/stationary_audits[0],"--run-dir",RUNS/stationary_audits[1],
      "--min-runs",2,"--min-steps",40000,
      "--output",stat_audit,"--reuse-if-valid"])
if not json.loads(stat_audit.read_text()).get("passed"):
    raise RuntimeError("Long-horizon independent stationary CUSUM audit failed")
archive=EVIDENCE/"pre_stable_horizon_calibration_20261120"
archive.mkdir(exist_ok=True)
for name in ("stationary_cusum.json","rate_cusum.json","drift_audit.json","stationary_audit.json"):
    src=EVIDENCE/name
    if src.exists(): shutil.copy2(src,archive/(name+".before_stable_horizon.json"))
for src,name in ((cal,"stationary_cusum.json"),(rate_cal,"rate_cusum.json"),
                 (drift_audit,"drift_audit.json"),(stat_audit,"stationary_audit.json")):
    shutil.copy2(src,EVIDENCE/name)
closed=[]
for seed in (9735,9736):
    closed.append((f"s_closed_stable_{seed}",seed))
from concurrent.futures import ThreadPoolExecutor, as_completed
def run_closed(item):
    name,seed=item
    c.run(name,seed,scenario="stationary",steps=1000,active=True,
          method="proposal_selective",require_closed_loop=False)
    print("CLOSED_LOOP_RUN_DONE",name,flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(run_closed,item) for item in closed]
    for fut in as_completed(futures): fut.result()
closed_audit=EVIDENCE/"closed_loop_stable_20261120.json"
call([sys.executable,"-m","drift_aware_bgd","audit-closed-loop",
      "--calibration",EVIDENCE/"rate_cusum.json",
      "--passive-audit",EVIDENCE/"stationary_audit.json",
      "--run-dir",RUNS/"s_closed_stable_9735",
      "--run-dir",RUNS/"s_closed_stable_9736",
      "--min-runs",2,"--min-steps",2000,"--max-normalized-q",0.05,
      "--output",closed_audit,"--reuse-if-valid"])
if not json.loads(closed_audit.read_text()).get("passed"):
    raise RuntimeError("Stable-horizon closed-loop audit failed")
if (EVIDENCE/"closed_loop.json").exists():
    shutil.copy2(EVIDENCE/"closed_loop.json",archive/"closed_loop.json.before_stable_horizon.json")
shutil.copy2(closed_audit,EVIDENCE/"closed_loop.json")
c._require_proofs()
receipt={"schema":"bc-stable-horizon-calibration-amendment-v1",
         "source_fingerprint":c.fingerprint,"batch_size":512,
         "gradient_reduction":"sum","stationary_reference_steps":20000,
         "normalizer":str(cal),"threshold_sources":[str(RUNS/n) for n in thresholds],
         "independent_stationary_audits":[str(RUNS/n) for n in stationary_audits],
         "drift_fit_sources":[str(p) for p in fit],"drift_audit_sources":[str(p) for p in hold],
         "closed_loop_sources":[str(RUNS/n) for n,_ in closed],
         "per_rate_fit_floor":0.5,"per_rate_audit_floor":0.5,
         "gates_passed":True}
(EVIDENCE/"stable_detector_ready_20261120.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print("STABLE_DETECTOR_READY",json.dumps(receipt),flush=True)
