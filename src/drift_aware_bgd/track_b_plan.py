"""Fail-closed Track B immutable job roster verification."""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from pathlib import Path
from .config import RunConfig
from .schedule import make_schedule
from .vbs_experiment import VBSRunConfig


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read_ledger(path):
    path=Path(path)
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty Track B ledger")
    ids={r["job_id"] for r in rows}
    if len(ids)!=len(rows):
        raise ValueError("Duplicate logical ID")
    fingerprints=set()
    for r in rows:
        job=r["job_id"]
        if not isinstance(job,str) or not job or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._" for c in job):
            raise ValueError("Unsafe job ID")
        if r["eval_split"] not in {"validation","test"}:
            raise ValueError("Unknown evaluator split")
        if r["runner"]=="bgd":
            cfg=RunConfig.from_dict(r["config"])
            if cfg.diffusion.mode!="none":
                raise ValueError("Track B forbids diffusion")
            if cfg.detector.enabled and cfg.detector.mode=="proposal_cusum":
                raise ValueError("Track B must not activate gated detector")
        elif r["runner"]=="vbs":
            cfg=VBSRunConfig.from_dict(r["config"])
        else:
            raise ValueError("Unknown runner")
        if len(make_schedule(cfg.stream))!=cfg.stream.total_steps:
            raise ValueError("Schedule mismatch: "+job)
        c=cfg.as_dict()
        for k in ("device","output_dir","checkpoint_interval"):
            c.pop(k,None)
        fingerprint=digest({"runner":r["runner"],"eval_split":r["eval_split"],"config":c,
                            "binding":r.get("binding")})
        if fingerprint in fingerprints:
            raise ValueError("Duplicate scientific run: "+job)
        fingerprints.add(fingerprint)
        deps=r.get("depends_on",[])
        if len(set(deps))!=len(deps) or job in deps or not set(deps)<=ids:
            raise ValueError("Invalid dependency: "+job)
        ref=r.get("reference_id")
        if ref is not None and ref not in ids:
            raise ValueError("Unknown reference: "+job)
        if r.get("binding") and r["binding"].get("source_job") not in deps:
            raise ValueError("Unbound calibration: "+job)
    graph={r["job_id"]:r.get("depends_on",[]) for r in rows}
    done=set()
    while len(done)<len(graph):
        ready={k for k,v in graph.items() if k not in done and set(v)<=done}
        if not ready:
            raise ValueError("Cyclic job dependencies")
        done.update(ready)
    return rows


def audit_ledger(path, manifest_path=None):
    rows=read_ledger(path)
    counts=dict(Counter(r["block"] for r in rows))
    states=dict(Counter(r.get("historical",{}).get("status","new") for r in rows))
    pending=len(rows)-states.get("historical_success",0)-states.get("historical_scientific_failure",0)
    if manifest_path:
        m=json.loads(Path(manifest_path).read_text())
        if m["logical_jobs"]!=len(rows) or m["counts_by_block"]!=counts or m["planned_nonterminal"]!=pending:
            raise ValueError("Ledger/manifest count disagreement")
        if pending>m["maximum_new_training_jobs"]:
            raise ValueError("Budget exceeded")
    return {"logical_jobs":len(rows),"blocks":counts,"historical_states":states,
            "planned_nonterminal":pending,"ledger_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "status":"configuration_preflight_passed_not_execution_validation"}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--ledger",default="configs/track_b/jobs.jsonl")
    p.add_argument("--manifest",default="configs/track_b/manifest.json")
    a=p.parse_args()
    print(json.dumps(audit_ledger(a.ledger,a.manifest),indent=2,sort_keys=True))
