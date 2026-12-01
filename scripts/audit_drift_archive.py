#!/usr/bin/env python3
"""Read-only archived run reconciliation. No training, no pickle loading."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def artifact(path, expected, size=None, check=True):
    if not path.is_file(): return {"path":str(path),"state":"MISSING"}
    if not check: return {"path":str(path),"state":"PRESENT_UNVERIFIED"}
    actual=digest(path)
    ok=(expected is None or actual==expected) and (size is None or path.stat().st_size==size)
    return {"path":str(path),"state":"VERIFIED" if ok and expected else ("NO_EXPECTED_HASH" if ok else "MISMATCH"),"sha256":actual,"expected":expected}

def inspect_summary(path,check_traces):
    s=json.loads(path.read_text())
    records=[]
    for name,value in s.get("completed_trace_hashes",{}).items():
        if Path(name).name!=name: raise ValueError("Invalid trace path")
        records.append(artifact(path.parent/name,value["sha256"],value.get("bytes"),check_traces))
    for key,name in [("vbs_environment_sha256","vbs_environment.jsonl"),("vbs_prequential_sha256","vbs_prequential.jsonl")]:
        if key in s: records.append(artifact(path.parent/name,s[key],check=check_traces))
    return {"sha256":digest(path),"summary":s,"trace_checks":records,
            "checkpoint_record":s.get("completed_checkpoint_record",s.get("vbs_checkpoint_sha256")),
            "checkpoint_replay_performed":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-traces",action="store_true",help="Stream-hash all available primary trace files; potentially many GB")
    p.add_argument("--output",type=Path,default=ROOT/"results/followup_20261201/archive_audit.json")
    a=p.parse_args()
    index=json.loads((ROOT/"docs/followup_20261201/primary_run_audit.json").read_text())
    primary=[]; paths=set()
    for j in index["rows"]:
        row={k:j.get(k) for k in ("job_id","state","block","seed","attempt_count","reason","summary_path")}
        rel=j.get("summary_path")
        if rel:
            path=ROOT/rel; paths.add(path.resolve())
            try:
                row.update(inspect_summary(path,a.verify_traces))
                expected=j.get("receipt_summary_sha256") or j.get("summary_sha256")
                row["receipt_matches"]=row["sha256"]==expected if expected else None
            except (OSError,ValueError,KeyError) as e:
                row["audit_error"]=str(e)
        primary.append(row)
    archive=[]; failures=[]
    for path in sorted((ROOT/"results").rglob("*.json")):
        if "followup_20261201" in path.parts: continue
        if path.name in {"summary.json","vbs_summary.json"} and path.resolve() not in paths:
            try: archive.append({"path":str(path.relative_to(ROOT)),**inspect_summary(path,False)})
            except (OSError,ValueError,KeyError) as e: archive.append({"path":str(path),"audit_error":str(e)})
        elif path.name=="failure.json":
            try: failures.append({"path":str(path.relative_to(ROOT)),"record":json.loads(path.read_text())})
            except (OSError,ValueError) as e: failures.append({"path":str(path),"audit_error":str(e)})
    out={"source_commit":index["source_commit"],"primary":primary,"other_archived_summaries":archive,
         "failure_files":failures,"primary_states":dict(Counter(r["state"] for r in primary)),
         "primary_receipt_hash_matches":sum(r.get("receipt_matches") is True for r in primary),
         "primary_receipt_hash_mismatches":sum(r.get("receipt_matches") is False for r in primary),
         "primary_audit_errors":sum("audit_error" in r for r in primary),
         "trace_states":dict(Counter(t["state"] for r in primary for t in r.get("trace_checks",[]))),
         "other_summary_count":len(archive),"other_unique_summary_hashes":len({r["sha256"] for r in archive if "sha256" in r}),
         "scope":"File integrity and archived metrics, not independent training, checkpoint replay, or verification of all raw metric calculations."}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in {"primary","other_archived_summaries","failure_files"}},indent=2))
    return int(bool(out["primary_receipt_hash_mismatches"] or out["primary_audit_errors"] or out["trace_states"].get("MISMATCH")))
if __name__=="__main__": raise SystemExit(main())
