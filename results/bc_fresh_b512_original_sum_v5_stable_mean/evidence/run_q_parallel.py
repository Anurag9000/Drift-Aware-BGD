#!/usr/bin/env python3
"""Three independent per-rate Q matching lanes after all calibration gates pass."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from bc_rerun import Campaign, RATES

ROOT=Path(__file__).resolve().parents[3]
RESULTS=Path(__file__).resolve().parents[1]
EVIDENCE=RESULTS/"evidence"
c=Campaign(RESULTS,"cuda")
c._require_proofs()

def write_once(path, obj):
    value=json.dumps(obj,sort_keys=True,indent=2)+"\n"
    if path.exists() and path.read_text()!=value:
        raise RuntimeError("Q audit artifact differs from existing output: "+str(path))
    if not path.exists(): path.write_text(value)

def one_rate(item):
    ix,rate=item
    fit=c.run(f"q_fit_R{rate}",9840+ix,rate=rate,active=True,method="proposal_selective")
    budget=EVIDENCE/f"constant_R{rate}.json"
    c.call("calibrate-proposal-constant","--run-dir",fit,"--min-steps",20000,
           "--output",budget,"--reuse-if-valid")
    ref=c.run(f"q_audit_selective_R{rate}",9850+ix,rate=rate,active=True,method="proposal_selective")
    const=c.run(f"q_audit_constant_R{rate}",9850+ix,rate=rate,active=True,
                method="proposal_constant",constant_budget=budget)
    def actual(path):
        summary=json.loads((path/"summary.json").read_text())
        if summary.get("status")!="completed": raise RuntimeError("incomplete Q run: "+str(path))
        return float(summary["posterior"]["cumulative_diffusion"])
    qref=actual(ref); qconst=actual(const)
    if qref<=0: raise RuntimeError(f"R={rate}: selective process Q is zero")
    gap=abs(qconst/qref-1.)
    proof={"schema":"bc-q-independent-audit-v1","rate":rate,"validation_only":True,
           "source_fingerprint":c.fingerprint,"selective_q":qref,"constant_q":qconst,
           "relative_gap":gap,"required_relative_gap":.1,"passed":gap<=.1,
           "budget_sha256":hashlib.sha256(budget.read_bytes()).hexdigest()}
    write_once(EVIDENCE/f"constant_R{rate}_audit.json",proof)
    if not proof["passed"]: raise RuntimeError(f"R={rate} constant-Q gap {gap:.1%} exceeds 10%")
    global_fit=EVIDENCE/f"global_R{rate}.json"
    subprocess.run([sys.executable,str(ROOT/"scripts/fit_global_q.py"),"--reference",str(fit),
                    "--rate",str(rate),"--output",str(global_fit)],cwd=ROOT,check=True)
    strength=json.loads(global_fit.read_text())["selected_strength"]
    glob=c.run(f"q_audit_global_R{rate}",9850+ix,rate=rate,active=True,
               method="proposal_global",diffusion_strength=strength)
    qglob=actual(glob); ggap=abs(qglob/qref-1.)
    gproof={"schema":"bc-independent-global-Q-audit-v1","rate":rate,
            "source_fingerprint":c.fingerprint,"global_strength":strength,
            "selective_q":qref,"global_q":qglob,"relative_gap":ggap,
            "required_relative_gap":.1,"passed":ggap<=.1,
            "fit_sha256":hashlib.sha256(global_fit.read_bytes()).hexdigest()}
    write_once(EVIDENCE/f"global_R{rate}_audit.json",gproof)
    if not gproof["passed"]: raise RuntimeError(f"R={rate} global-Q gap {ggap:.1%} exceeds 10%")
    return {"rate":rate,"passed":True,"constant_gap":gap,"global_gap":ggap}

if __name__=="__main__":
    results=[]; errors=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(one_rate,(ix,rate)):rate for ix,rate in enumerate(RATES)}
        for fut in as_completed(futures):
            rate=futures[fut]
            try:
                value=fut.result(); results.append(value); print("Q_LANE_PASS",json.dumps(value),flush=True)
            except Exception as exc:
                errors.append((rate,repr(exc))); print("Q_LANE_FAIL",rate,repr(exc),flush=True)
    print("Q_BATCH_SUMMARY",json.dumps({"passed":not errors,"results":results,"errors":errors}),flush=True)
    raise SystemExit(bool(errors))
