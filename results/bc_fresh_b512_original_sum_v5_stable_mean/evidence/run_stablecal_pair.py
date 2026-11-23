from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[3]
RESULTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from bc_rerun import Campaign
c=Campaign(RESULTS,"cuda")
jobs=[("s_thresh_stable_9737",9737),("s_audit_stable_9738",9738)]
def run(job):
 name,seed=job
 print("START",name,"seed",seed,"batch",512,"steps",20000,flush=True)
 c.run(name,seed,scenario="stationary",steps=20000)
 print("DONE",name,flush=True)
 return name
errors=[]
with ThreadPoolExecutor(max_workers=2) as pool:
 futures={pool.submit(run,j):j[0] for j in jobs}
 for f in as_completed(futures):
  try: print("COMPLETE",f.result(),flush=True)
  except Exception as e: errors.append((futures[f],repr(e))); print("FAIL",futures[f],repr(e),flush=True)
print("SUMMARY",json.dumps({"completed":2-len(errors),"expected":2,"errors":errors}),flush=True)
raise SystemExit(bool(errors))
