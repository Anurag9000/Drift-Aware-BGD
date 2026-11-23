from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[3]
RESULTS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from bc_rerun import Campaign
c=Campaign(RESULTS,"cuda")
jobs=[("s_normalizer_stable_9730",9730),
      ("s_thresh_stable_9731",9731),
      ("s_thresh_stable_9732",9732),
      ("s_audit_stable_9733",9733),
      ("s_audit_stable_9734",9734)]
def run(job):
    name,seed=job
    print("START",name,"seed",seed,"batch",512,"steps",20000,flush=True)
    c.run(name,seed,scenario="stationary",steps=20000)
    print("DONE",name,flush=True)
    return name
errors=[]
with ThreadPoolExecutor(max_workers=5) as pool:
    futures={pool.submit(run,j):j[0] for j in jobs}
    for fut in as_completed(futures):
        try: print("COMPLETE",fut.result(),flush=True)
        except Exception as exc:
            errors.append((futures[fut],repr(exc)))
            print("FAIL",futures[fut],repr(exc),flush=True)
print("SUMMARY",json.dumps({"completed":5-len(errors),"expected":5,"errors":errors}),flush=True)
raise SystemExit(bool(errors))
