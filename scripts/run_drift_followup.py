#!/usr/bin/env python3
"""Run the independent follow-up ledger. Single-seed exploratory validation; optional frozen heldout assessment; no hidden oracle.

Calibration policies are fitted on disjoint stationary traces; failed policies
are explicitly blocked. The main campaign is exploratory even if audit passes.
Every output directory is owned by one immutable job, not the Track B fleet.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from drift_aware_bgd.config import RunConfig, DetectorConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.proposal_thresholds import (
    fit_disjoint_cusum_thresholds, replay_stationary_alarm_rate)
from drift_aware_bgd.provenance import source_fingerprint
from drift_aware_bgd.schedule import make_schedule

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/followup_20261201/jobs.jsonl"
MANIFEST = PLAN.with_name("manifest.json")
PHASES = ("calibration", "development", "closed_loop", "q_audit", "reference", "main", "heldout")
SIGNALS = {"surprise":"prequential_nll","kl":"lagged_posterior_kl",
           "conflict":"lagged_gradient_conflict"}

def read(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def ledger_identity():
    return hashlib.sha256((sha(PLAN)+sha(MANIFEST)+sha(Path(__file__))).encode()).hexdigest()

def group_of(j):
    return j.get("calibration_group","permuted")

def calibration_path(root,j):
    return root/("calibration-"+group_of(j)+".json")

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    tmp.replace(path)

def load_plan():
    jobs=rows(PLAN); spec=read(MANIFEST)
    if len(jobs)!=spec["jobs"] or dict(Counter(j["block"] for j in jobs))!=spec["counts"]:
        raise ValueError("Ledger count mismatch")
    ids=[j["job_id"] for j in jobs]
    if len(ids)!=len(set(ids)) or any(Path(i).name!=i for i in ids):
        raise ValueError("Duplicate or invalid job IDs")
    if spec.get("replicates_per_condition") != 1:
        raise ValueError("Expected strict single-seed protocol")
    keys=[]
    for j in jobs:
        item=json.loads(json.dumps(j)); item.pop("job_id")
        item.pop("priority_tier",None); item.pop("execution_order",None); c=item["config"]
        for k in ("seed", "output_dir"): c.pop(k,None)
        for k in ("training_seed","transformation_seed"): c["stream"].pop(k,None)
        keys.append(json.dumps(item,sort_keys=True))
    if len(keys)!=len(set(keys)):
        raise ValueError("Repeated seed-normalized experiment condition")
    validate_priority(jobs,spec)
    return jobs,spec

def policy_config(job, spec, calibration, *, dummy=False):
    c=json.loads(json.dumps(job["config"]))
    p=job["detector_policy"]
    if p!="off":
        if dummy:
            normalizers={k:{"median":0.,"mad":0.,"scale_floor":1.} for k in SIGNALS}
            params={"cusum_low":1.,"cusum_high":5.,"cusum_kappa":.35}
        else:
            selected=calibration.get("policies",{}).get(p,{})
            if selected.get("status")!="fitted":
                raise ValueError("Detector calibration unavailable: "+p)
            normalizers=calibration["normalizers"]
            params=selected["selected"]
        c["detector"].update(spec["detectors"][p])
        c["detector"].update(enabled=True,calibration=normalizers,
            **{k:params[k] for k in ("cusum_low","cusum_high","cusum_kappa")})
    return c

def preflight(jobs,spec):
    for j in jobs:
        if j.get("runner")=="vbs":
            from drift_aware_bgd.vbs_experiment import VBSRunConfig
            VBSRunConfig.from_dict(j["config"]); continue
        c=RunConfig.from_dict(policy_config(j,spec,{},dummy=True))
        schedule=make_schedule(c.stream)
        if len(schedule)!=c.stream.total_steps:
            raise ValueError(j["job_id"]+" horizon mismatch")
        if c.stream.scenario=="balanced":
            if len(schedule.transitions())!=c.stream.num_domains-1:
                raise ValueError(j["job_id"]+" boundary count mismatch")
            if len(set(schedule.exposure_counts()))!=1:
                raise ValueError(j["job_id"]+" exposure imbalance")
        if j["eval_split"]!=("test" if j["phase"]=="heldout" else "validation") or c.diffusion.mode=="oracle":
            raise ValueError("Forbidden evaluation or oracle protocol")
    return {"status":"configuration_preflight_only","jobs":len(jobs),
            "ledger_sha256":ledger_identity(),"planned_updates":sum(j["config"]["stream"]["total_steps"] for j in jobs),
            "counts":spec["counts"]}

def receipt_path(root,j):
    return root/"receipts"/(j["job_id"]+".json")

def verified(root,j):
    receipt=receipt_path(root,j)
    if not receipt.exists(): return None
    r=read(receipt)
    if r.get("status")!="VERIFIED_COMPLETE": return None
    d=root/"runs"/j["job_id"]
    if j.get("runner")=="vbs":
        from drift_aware_bgd.vbs_experiment import validate_vbs_experiment
        if r.get("ledger_sha256")!=ledger_identity() or r.get("source")!=source_fingerprint() or any(not (d/f).is_file() or sha(d/f)!=r.get(k) for f,k in (("vbs_summary.json","summary_sha256"),("vbs_manifest.json","manifest_sha256"),("vbs_prequential.jsonl","trace_sha256"))) or not validate_vbs_experiment(d)["valid"]:
            raise ValueError("Stale VBS receipt: "+j["job_id"])
        return read(d/"vbs_summary.json")
    if (r.get("ledger_sha256")!=ledger_identity() or r.get("source")!=source_fingerprint()
            or not (d/"summary.json").exists() or sha(d/"summary.json")!=r.get("summary_sha256")
            or not (d/"manifest.json").exists() or sha(d/"manifest.json")!=r.get("manifest_sha256")
            or not (d/"prequential.jsonl").exists() or sha(d/"prequential.jsonl")!=r.get("trace_sha256")):
        raise ValueError("Stale or changed receipt: "+j["job_id"])
    return read(d/"summary.json")

def fit_group(jobs,spec,root,group):
    import statistics
    groups={k:[] for k in ("normalizer","threshold","passive_audit")}
    provenance=[]
    warmups=set()
    identities=set()
    for j in jobs:
        role=j.get("calibration_role")
        if role is None or group_of(j)!=group: continue
        if verified(root,j) is None:
            raise ValueError("Incomplete calibration source: "+j["job_id"])
        p=root/"runs"/j["job_id"]/"prequential.jsonl"
        trace=rows(p)
        if len(trace)!=j["config"]["stream"]["total_steps"] or any(x["step"]!=i for i,x in enumerate(trace,1)):
            raise ValueError("Invalid calibration trace")
        groups[role].append(trace)
        warmups.add(j["config"]["detector"]["warmup_steps"])
        identities.add((j["config"]["seed"],j["config"]["stream"]["training_seed"]))
        provenance.append({"job_id":j["job_id"],"role":role,"trace_sha256":sha(p)})
    if [len(groups[k]) for k in groups]!=[1,1,1]:
        raise ValueError("Unexpected calibration cohort")
    if len(warmups)!=1 or len(identities)!=3:raise ValueError("Calibration roles must have distinct seeds and one common warmup")
    warmup=next(iter(warmups))
    normals={}
    for k,field in SIGNALS.items():
        a=[float(r[field]) for trace in groups["normalizer"] for r in trace[warmup:] if r.get(field) is not None]
        if len(a)<100 or not all(math.isfinite(v) for v in a):
            raise ValueError("Insufficient finite calibration values")
        m=statistics.median(a)
        normals[k]={"median":m,"mad":statistics.median(abs(v-m) for v in a),
                    "scale_floor":max(1e-6,abs(m)*1e-3)}
    policies={}
    for name,overrides in spec["detectors"].items():
        base=DetectorConfig(mode="proposal_cusum",enabled=False,warmup_steps=warmup,**overrides)
        try:
            fitted=fit_disjoint_cusum_thresholds(groups["threshold"],normals,base)
            selected=fitted["selected"]
            candidate=replace(base,enabled=True,calibration=normals,
                **{k:selected[k] for k in ("cusum_kappa","cusum_low","cusum_high")})
            audit=[replay_stationary_alarm_rate(t,candidate) for t in groups["passive_audit"]]
            n=sum(x["eligible_steps"] for x in audit)
            far=1000*sum(x["alarms"] for x in audit)/n
            active=sum(x["active_steps"] for x in audit)/n
            policies[name]={"status":"fitted","selected":selected,"fit":fitted,
                "independent_passive_audit":audit,"audit_far":far,"audit_active":active,
                "passive_gate_passed":far<=1 and active<=.05}
        except ValueError as e:
            policies[name]={"status":"INCONCLUSIVE","reason":str(e)}
    doc={"status":"exploratory_calibration","ledger_sha256":ledger_identity(),
         "source":source_fingerprint(),"sources":provenance,
         "normalizers":normals,"policies":policies}
    dump(root/("calibration-"+group+".json"),doc)
    return doc

def fit(jobs,spec,root):
    outcomes={}
    for group in sorted({group_of(j) for j in jobs if j.get("calibration_role")}):
        try:
            outcomes[group]=fit_group(jobs,spec,root,group)
        except ValueError as e:
            p=root/("calibration-"+group+".json")
            if p.exists(): raise
            outcomes[group]={"status":"BLOCKED","reason":str(e)}
    dump(root/"calibration-status.json",outcomes)
    return outcomes

def get_calibration(root,j):
    p=calibration_path(root,j)
    if not p.exists(): return {}
    c=read(p)
    if c["ledger_sha256"]!=ledger_identity() or c["source"]!=source_fingerprint():
        raise ValueError("Calibration identity mismatch")
    return c

def fit_budget(jobs,root):
    budgets={}
    keys={j["budget_key"]:(group_of(j),j["config"]["stream"]["transition_steps"])
          for j in jobs if j.get("budget_key")}
    for key,(dataset,R) in sorted(keys.items()):
        group=[j for j in jobs if j["phase"]=="development" and j["method"]=="corrected"
               and group_of(j)==dataset and j["config"]["stream"]["transition_steps"]==R and not j.get("budget_source_key") and not j.get("q_role")]
        values=[]
        explicit=[j for j in jobs if j.get("budget_source_key")==key]
        if explicit: group=explicit
        for j in group:
            s=verified(root,j)
            if s is None: continue
            v0=j["config"]["bgd"]["std_init"]**2
            q=s["posterior"]["cumulative_diffusion"]/(s["parameters"]*v0*s["completed_steps"])
            if not math.isfinite(q) or q<0: raise ValueError("Invalid development Q")
            values.append({"job_id":j["job_id"],"normalized_q_per_update":q})
        budgets[key]={"status":"fitted" if len(values)==1 else "BLOCKED",
            "strength":statistics.mean(x["normalized_q_per_update"] for x in values) if len(values)==1 else None,
            "source_values":values}
    doc={"ledger_sha256":ledger_identity(),"source":source_fingerprint(),"budgets":budgets}
    dump(root/"budgets.json",doc); return doc

def load_budget(root,key):
    p=root/"budgets.json"
    if not p.exists(): raise ValueError("Development budget not available")
    doc=read(p)
    if doc["ledger_sha256"]!=ledger_identity() or doc["source"]!=source_fingerprint():
        raise ValueError("Budget identity mismatch")
    b=doc["budgets"][key]
    if b["status"]!="fitted": raise ValueError("Independent budget fit incomplete")
    return b["strength"]


def q_value(summary):
    value=float(summary["posterior"]["cumulative_diffusion"])
    if not math.isfinite(value) or value < 0: raise ValueError("Invalid injected Q")
    return value

def fit_q(jobs, root):
    studies={}
    for study in sorted({j["q_study"] for j in jobs if j.get("q_role")=="fit"}):
        cohort=[j for j in jobs if j.get("q_study")==study and j.get("q_role")=="fit"]
        ref=next(j for j in cohort if j["q_variant"]=="reference")
        summary=verified(root,ref)
        target=q_value(summary) if summary is not None else 0
        out={}
        for variant in sorted({j["q_variant"] for j in cohort}-{"reference"}):
            candidates=[]
            grid=[j for j in cohort if j["q_variant"]==variant]
            for j in grid:
                s=verified(root,j)
                if s is not None and target>0:
                    candidates.append({"job_id":j["job_id"],"strength":j["config"]["diffusion"]["strength"],"gap":abs(q_value(s)/target-1)})
            best=min(candidates,key=lambda x:(x["gap"],x["strength"])) if len(candidates)==len(grid) and candidates else None
            out[variant]={"status":"fitted" if best and best["gap"]<=.15 else "BLOCKED","selected":best,"candidates":candidates}
        studies[study]=out
    dump(root/"matched-q-fit.json",{"ledger_sha256":ledger_identity(),"source":source_fingerprint(),"studies":studies})

def audit_q(jobs,root):
    studies={}
    for study in sorted({j["q_study"] for j in jobs if j.get("q_role")=="audit"}):
        cohort=[j for j in jobs if j.get("q_study")==study and j.get("q_role")=="audit"]
        ref=next(j for j in cohort if j["q_variant"]=="reference")
        s=verified(root,ref); target=q_value(s) if s is not None else 0
        studies[study]={}
        for j in cohort:
            if j["q_variant"]=="reference":continue
            r=verified(root,j);gap=abs(q_value(r)/target-1) if r is not None and target>0 else None
            studies[study][j["q_variant"]]={"status":"passed" if gap is not None and gap<=.15 else "BLOCKED","relative_gap":gap,"job_id":j["job_id"]}
    dump(root/"matched-q-audit.json",{"ledger_sha256":ledger_identity(),"source":source_fingerprint(),"studies":studies})

def q_strength(j,root):
    def proof(name):
        p=root/name
        if not p.exists():raise ValueError("Missing "+name)
        d=read(p)
        if d["ledger_sha256"]!=ledger_identity() or d["source"]!=source_fingerprint():raise ValueError("Stale matched Q evidence")
        return d["studies"][j["q_study"]][j["q_variant"]]
    fit=proof("matched-q-fit.json")
    if fit["status"]!="fitted":raise ValueError("Q fit failed")
    if j["q_role"]=="main" and proof("matched-q-audit.json")["status"]!="passed":
        raise ValueError("Independent Q audit failed")
    return fit["selected"]["strength"]

def competence_ok(root,group):
    p=root/"competence.json"
    if not p.exists():return False
    doc=read(p)
    return doc.get("ledger_sha256")==ledger_identity() and doc.get("source")==source_fingerprint() and doc.get("groups",{}).get(group,{}).get("passed") is True

def fit_competence(jobs,root):
    groups={}
    for j in jobs:
        if not j.get("competence_gate"):continue
        s=verified(root,j)
        accuracy=(s or {}).get("retention",{}).get("final_mean_accuracy_seen")
        groups[j["competence_gate"]]={"passed":isinstance(accuracy,(int,float)) and accuracy>=.5,"accuracy":accuracy,"job_id":j["job_id"]}
    dump(root/"competence.json",{"ledger_sha256":ledger_identity(),"source":source_fingerprint(),"groups":groups})

def execute_vbs(j,root,data_root,device,meta,path):
    from drift_aware_bgd.vbs_experiment import VBSRunConfig, validate_vbs_experiment
    cfg=json.loads(json.dumps(j["config"]));out=root/"runs"/j["job_id"]
    cfg.update(output_dir=str(out.resolve()),device=device)
    run=VBSRunConfig.from_dict(cfg); frozen=root/"resolved_configs"/(j["job_id"]+".json")
    frozen.parent.mkdir(parents=True,exist_ok=True)
    if frozen.exists() and VBSRunConfig.load(frozen).digest()!=run.digest():raise ValueError("Changed VBS config")
    run.save(frozen)
    log=root/"logs"/(j["job_id"]+".log");log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a") as f:
        done=subprocess.run([sys.executable,"-m","drift_aware_bgd","vbs-neural","--ensure","--config",str(frozen),"--no-download","--data-root",str(data_root),"--eval-split","validation"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if done.returncode:
        dump(path,{**meta,"status":"REVIEW_REQUIRED","returncode":done.returncode,"log":str(log)})
        return "REVIEW_REQUIRED"
    verdict=validate_vbs_experiment(out)
    if not verdict["valid"]:
        dump(path,{**meta,"status":"REVIEW_REQUIRED","audit":verdict});return "REVIEW_REQUIRED"
    dump(path,{**meta,"status":"VERIFIED_COMPLETE","config_digest":run.digest(),"summary_sha256":sha(out/"vbs_summary.json"),"manifest_sha256":sha(out/"vbs_manifest.json"),"trace_sha256":sha(out/"vbs_prequential.jsonl"),"audit":verdict})
    return "VERIFIED_COMPLETE"

def reference_values(jobs,root):
    groups={}
    for j in jobs:
        if not j.get("target_reference"):continue
        s=verified(root,j)
        if s is None:continue
        p=root/"runs"/j["job_id"]/"evaluations.jsonl"
        last=rows(p)[-1];domain=j["config"]["stream"]["stationary_domain"]
        if last["step"]!=j["config"]["stream"]["total_steps"]:raise ValueError("Incomplete target")
        groups.setdefault(j["target_reference"],{})[domain]={"accuracy":last["accuracies"][domain],"job_id":j["job_id"],"sha256":sha(p)}
    return groups

def heldout_ready(jobs,root):
    """Do not unlock test evaluation with missing or failed validation gates."""
    p=root/"calibration-permuted.json"
    if not p.exists():return False
    c=read(p)
    if c.get("ledger_sha256")!=ledger_identity() or c.get("source")!=source_fingerprint():return False
    policy=c.get("policies",{}).get("corrected",{})
    if policy.get("status")!="fitted" or not policy.get("passive_gate_passed"):return False
    stationarity=[j for j in jobs if j["block"]=="C02" and j["method"]=="corrected"]
    if len(stationarity)!=1 or verified(root,stationarity[0]) is None:return False
    job=stationarity[0]
    trace=rows(root/"runs"/job["job_id"]/"prequential.jsonl")[job["config"]["detector"]["warmup_steps"]:]
    if not trace:return False
    far=1000*sum(bool(t.get("alarm")) for t in trace)/len(trace)
    occupancy=sum(bool(t.get("alarm_active")) for t in trace)/len(trace)
    return far<=1 and occupancy<=.05

def execute(j,spec,root,data_root,device,allow_infra_retry):
    path=receipt_path(root,j); path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return "BUSY"
        if path.exists():
            status=read(path).get("status")
            if status=="VERIFIED_COMPLETE":
                verified(root,j); return status
            if status in {"SCIENTIFIC_FAILURE","REVIEW_REQUIRED"} or (status=="INFRASTRUCTURE_FAILURE" and not allow_infra_retry):
                return status
        p=j["detector_policy"]; c=get_calibration(root,j) if p!="off" else {}
        meta={"job_id":j["job_id"],"ledger_sha256":ledger_identity(),"source":source_fingerprint(),
              "scope":"single_seed_exploratory_"+j["eval_split"]}
        if j.get("runner")=="vbs":return execute_vbs(j,root,data_root,device,meta,path)
        try:
            if j["phase"]=="heldout" and not heldout_ready(rows(PLAN),root):raise ValueError("Corrected-policy independent validation gate failed or missing")
            if j.get("requires_competence") and not competence_ok(root,j["requires_competence"]):raise ValueError("CIFAR competence gate failed or missing")
            cfg=policy_config(j,spec,c)
            if j.get("q_role") in {"audit","main"} and j.get("q_variant") not in {"reference","none"}:
                cfg["diffusion"]["strength"]=q_strength(j,root)
                meta["matched_q_fit_sha256"]=sha(root/"matched-q-fit.json")
                if j["q_role"]=="main":meta["matched_q_audit_sha256"]=sha(root/"matched-q-audit.json")
            if j["budget_key"]:
                cfg["diffusion"]["strength"]=load_budget(root,j["budget_key"])
            if p!="off":
                meta["calibration_sha256"]=sha(calibration_path(root,j))
                meta["passive_gate_passed"]=c["policies"][p]["passive_gate_passed"]
                if not meta["passive_gate_passed"]:meta["scope"]="diagnostic_failed_passive_audit_"+j["eval_split"]
            if j["budget_key"]: meta["budget_sha256"]=sha(root/"budgets.json")
        except (ValueError, KeyError) as e:
            dump(path,{**meta,"status":"BLOCKED","reason":str(e)}); return "BLOCKED"
        out=root/"runs"/j["job_id"]; cfg["output_dir"]=str(out.resolve())
        cfg["device"]=device
        run=RunConfig.from_dict(cfg)
        frozen=root/"resolved_configs"/(j["job_id"]+".json")
        if frozen.exists() and RunConfig.load(frozen).digest()!=run.digest():
            raise ValueError("Refuse changed resolved config: "+j["job_id"])
        run.save(frozen)
        log=root/"logs"/(j["job_id"]+".log"); log.parent.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,"-m","drift_aware_bgd","ensure-run","--config",str(frozen),
             "--data-root",str(data_root),"--no-download","--eval-split",j["eval_split"]]
        with log.open("a") as f:
            done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if done.returncode!=0:
            failure=out/"failure.json"
            status="SCIENTIFIC_FAILURE" if failure.exists() and "FloatingPointError" in failure.read_text() else "INFRASTRUCTURE_FAILURE"
            dump(path,{**meta,"status":status,"returncode":done.returncode,"log":str(log)})
            return status
        verdict=validate_run(out)
        if not verdict["valid"] or not verdict["source_code_matches_current"]:
            dump(path,{**meta,"status":"INFRASTRUCTURE_FAILURE","audit":verdict})
            return "INFRASTRUCTURE_FAILURE"
        dump(path,{**meta,"status":"VERIFIED_COMPLETE","config_digest":run.digest(),
                   "summary_sha256":sha(out/"summary.json"),"manifest_sha256":sha(out/"manifest.json"),
                   "trace_sha256":sha(out/"prequential.jsonl"),"audit":verdict})
        return "VERIFIED_COMPLETE"


def passive_report(jobs,root):
    """Prequential replay, calibration and audit are independent of drift truth."""
    from drift_aware_bgd.passive_alarm_calibration import _simulate
    from drift_aware_bgd.metrics import detection_metrics
    grids={"page_hinkley":(2.,5.,10.,20.,50.,100.),
           "adwin":(.0001,.0005,.001,.002,.01,.05),
           "bocpd":(.05,.1,.2,.4,.6,.8,.95)}
    result={}
    for group in sorted({group_of(j) for j in jobs if j.get("calibration_role")}):
        cohort={j["calibration_role"]:j for j in jobs if group_of(j)==group and j.get("calibration_role")}
        a=cohort["threshold"];b=cohort["passive_audit"]
        if verified(root,a) is None or verified(root,b) is None:
            result[group]={"status":"BLOCKED","reason":"independent source traces incomplete"};continue
        def source(j):
            p=root/"runs"/j["job_id"]/"prequential.jsonl"
            return [float(r["prequential_nll"]) for r in rows(p)]
        fit,audit=source(a),source(b);warm=a["config"]["detector"]["warmup_steps"]
        fit,audit=fit[warm:],audit[warm:]
        record={}
        # Keep evaluation on the declared stable, no-diffusion trajectories only.
        drifts=[j for j in jobs if group_of(j)==group and j["phase"]=="main" and j["method"]=="stable" and j["detector_policy"]=="off" and j.get("runner")!="vbs"]
        for name,grid in grids.items():
            try:
                candidates=[{"threshold":t,"far":1000*len(_simulate(fit,name,t,{}))/len(fit)} for t in grid]
                eligible=[x for x in candidates if x["far"]<=1.]
                if not eligible:
                    record[name]={"status":"BLOCKED","candidates":candidates};continue
                selected=(max if name=="adwin" else min)(eligible,key=lambda x:x["threshold"])
                far=1000*len(_simulate(audit,name,selected["threshold"],{}))/len(audit)
                scores=[]
                if far<=1.:
                    for j in drifts:
                        if verified(root,j) is None:continue
                        values=source(j);w=j["config"]["detector"]["warmup_steps"]
                        alarms=[i+w for i in _simulate(values[w:],name,selected["threshold"],{})]
                        schedule=make_schedule(RunConfig.from_dict(j["config"]).stream)
                        scores.append({"job_id":j["job_id"],"metrics":detection_metrics(alarms,schedule.transitions(),len(values))})
                record[name]={"status":"evaluated" if far<=1 else "BLOCKED","selected":selected,"independent_audit_far":far,"candidates":candidates,"drift_scores":scores,"threshold_job":a["job_id"],"audit_job":b["job_id"]}
            except (ImportError,ValueError,FloatingPointError) as exc:
                record[name]={"status":"BLOCKED","reason":str(exc)}
        result[group]=record
    dump(root/"passive_baselines.json",{"scope":"single-seed passive replay; no closed-loop claims","ledger_sha256":ledger_identity(),"source":source_fingerprint(),"groups":result})
    return result

def report(jobs,root):
    result=[]; boundaries=[]; comparisons=[]; keyed={}
    refs=reference_values(jobs,root)
    for j in jobs:
        c=j["config"]; s=verified(root,j)
        p=receipt_path(root,j)
        state=read(p).get("status") if p.exists() else "NOT_RUN"
        receipt=read(p) if p.exists() else {}
        row={"passive_gate_passed":receipt.get("passive_gate_passed"),"scientific_scope":receipt.get("scope"),"job_id":j["job_id"],"block":j["block"],"phase":j["phase"],
             "method":j["method"],"dataset":c["stream"]["name"],"calibration_group":group_of(j),"seed":c["seed"],"J":c["stream"]["num_domains"],
             "R":c["stream"]["transition_steps"],"N":c["stream"]["total_steps"],
             "scenario":c["stream"]["scenario"],"state":state,
             "priority_tier":j["priority_tier"],"execution_order":j["execution_order"]}
        if s is not None and j.get("runner")=="vbs":
            row.update(vbs_summary=s,comparison_scope="VBS experimental; no comparable retention AUC")
        elif s is not None:
            ret=s.get("retention",{})
            row.update(nll=s.get("mean_prequential_nll"),retention=ret.get("mean_retention_auc"),
                forgetting=ret.get("mean_final_forgetting"),final_accuracy=ret.get("final_mean_accuracy_seen"),
                wall_seconds=s.get("wall_seconds"),training_backwards=s.get("training_backwards"),
                stream_examples=s.get("stream_examples"),training_forwards=s.get("training_forwards"),prediction_forwards=s.get("prediction_forwards"),
                final_brier=s.get("final_mean_brier"),final_ece=s.get("final_mean_ece"))
            for metric in ("mean_prequential_accuracy","mean_prequential_brier","rate_tracking","latent_rate_diagnostics","gaussian_population_rate_tracking","gaussian_population_rate_diagnostics","stable_false_alarms","detection","posterior","exposure_accounting","peak_cuda_allocated_bytes","evaluation_forwards","transient_recovery","multi_excursion_recovery"):
                if metric in s: row[metric]=s[metric]
            out=root/"runs"/j["job_id"]
            trace=rows(out/"prequential.jsonl")
            if j.get("target_key"):
                from drift_aware_bgd.metrics import adaptation_delay_metrics
                targets=refs.get(j["target_key"],{})
                if len(targets)==row["J"]:
                    schedule=make_schedule(RunConfig.from_dict(policy_config(j,read(MANIFEST),{},dummy=True)).stream)
                    row["independent_adaptation"]=adaptation_delay_metrics(rows(out/"evaluations.jsonl"),schedule.transitions(),{d:x["accuracy"] for d,x in targets.items()})
                else:row["independent_adaptation"]={"status":"unavailable","reason":"missing_reference_runs"}
            elif j["phase"] in {"main","heldout"}:
                row["independent_adaptation"]={"status":"unavailable","reason":"not_in_focused_reference_scope"}
            eligible=trace[c["detector"]["warmup_steps"]:]
            if eligible:
                row.update(gate_active_fraction=sum(bool(x.get("alarm_active")) for x in eligible)/len(eligible),
                    diffusion_active_fraction=sum(float(x.get("added_variance_mean",0))>0 for x in eligible)/len(eligible),
                    false_alarms_per_1000=1000*sum(bool(x.get("alarm")) for x in eligible)/len(eligible)
                        if c["stream"]["scenario"] in {"stationary","stationary_noise"} else None,
                    precision_discount_sum=sum(float(x.get("precision_discount_mean",0)) for x in trace),
                    entropy_increase_sum=sum(float(x.get("entropy_increase_mean",0)) for x in trace),
                    process_noise_kl_sum=sum(float(x.get("process_noise_kl_mean",0)) for x in trace),
                    cumulative_diffusion=s.get("posterior",{}).get("cumulative_diffusion"))
            # Evaluator-only ordinal analysis: a boundary is not an independent seed.
            for i,event in enumerate(s.get("recurrence",[]),1):
                boundaries.append({"job_id":j["job_id"],"seed":c["seed"],
                    "method":j["method"],"J":row["J"],"R":row["R"],"N":row["N"],
                    "boundary_ordinal":i,**event})
        result.append(row)
        if s is not None and j["phase"] in {"main","heldout"} and j.get("runner")!="vbs":
            # Exact stream and seed, including ramp, severity, visits and noise.
            key=json.dumps({"stream":c["stream"],"model":c["model"],"split":j["eval_split"],"q_study":j.get("q_study"),"seed":c["seed"],"mc_samples":c["bgd"]["mc_samples"],"prediction_samples":c["bgd"]["prediction_samples"]},sort_keys=True,separators=(",",":"))
            keyed.setdefault(key,[]).append(row)
    for key,group in keyed.items():
        baseline=[r for r in group if r["method"]=="stable"] or [r for r in group if r["method"]=="original"]
        if len(baseline)!=1: continue
        b=baseline[0]
        for r in group:
            if r["job_id"]==b["job_id"]: continue
            d={k:r[k]-b[k] for k in ("nll","retention","forgetting","final_accuracy","wall_seconds","cumulative_diffusion")
               if isinstance(r.get(k),(int,float)) and isinstance(b.get(k),(int,float))}
            comparisons.append({"baseline_job":b["job_id"],"treatment_job":r["job_id"],
                "dataset":r["dataset"],"method":r["method"],"seed":r["seed"],"stream":json.loads(key),"differences":d})
    # C25 reference and stable main trajectories are exact C05 aliases.
    # Do not retrain or count them as independent observations.
    by_id={row["job_id"]:row for row in result}
    matched=[]
    reuse=read(MANIFEST).get("pruning",{}).get("reused_q_controls",{})
    for j in jobs:
        if j.get("q_role")!="main":continue
        cohort={old:new for old,new in reuse.items() if old.startswith("C25-"+j["q_study"]+"-main-")}
        reference=next((new for old,new in cohort.items() if "-ref-" in old),None)
        control=next((new for old,new in cohort.items() if "-control-" in old),None)
        a=by_id.get(reference,{})
        b=by_id[j["job_id"]]
        record={"study":j["q_study"],"variant":j["q_variant"],"job_id":j["job_id"],
                "reference_job":reference,"stable_control_job":control,"state":b["state"]}
        q=a.get("cumulative_diffusion");other=b.get("cumulative_diffusion")
        if isinstance(q,(int,float)) and q>0 and isinstance(other,(int,float)):
            gap=abs(other/q-1)
            record.update(realized_q_relative_gap=gap,realized_q_within_15_percent=gap<=.15)
        record["differences_vs_corrected"]={k:b[k]-a[k] for k in ("nll","retention","forgetting","final_accuracy","wall_seconds") if isinstance(a.get(k),(int,float)) and isinstance(b.get(k),(int,float))}
        matched.append(record)
    doc={"matched_q_main_comparisons":matched,"scope":"single-seed exploratory; no across-seed inference; incomplete and failed rows retained","reference_targets":refs,"aliases":read(MANIFEST).get("aliases",{}),
         "counts":dict(Counter(r["state"] for r in result)),"seed_level":result,
         "boundary_events":boundaries,"paired_seed_differences":comparisons}
    dump(root/"analysis.json",doc); return doc["counts"]


def budget_sources(jobs,j):
    exact=[x for x in jobs if x.get("budget_source_key")==j.get("budget_key")]
    return exact or [x for x in jobs if x["phase"]=="development" and x["method"]=="corrected"
        and group_of(x)==group_of(j) and x["config"]["stream"]["transition_steps"]==j["config"]["stream"]["transition_steps"] and not x.get("budget_source_key") and not x.get("q_role")]

def priority_dependencies(jobs,j):
    deps=[]
    if j["detector_policy"]!="off" or j["phase"]=="heldout":
        deps.extend(x for x in jobs if x.get("calibration_role") and group_of(x)==group_of(j))
    if j.get("budget_key"):
        sources=budget_sources(jobs,j)
        if len(sources)!=1:raise ValueError("Single-seed dose dependency must have exactly one source: "+j["job_id"])
        deps.extend(sources)
    if j.get("q_role") in {"audit","main"}:
        deps.extend(x for x in jobs if x.get("q_study")==j["q_study"] and
            (x.get("q_role")=="fit" or j["q_role"]=="main" and x.get("q_role")=="audit"))
    if j.get("requires_competence"):
        deps.extend(x for x in jobs if x.get("competence_gate")==j["requires_competence"])
    if j["phase"]=="heldout":
        deps.extend(x for x in jobs if x["block"]=="C02" and x["method"]=="corrected")
    return sorted({x["job_id"] for x in deps})

def validate_priority(jobs,spec):
    tiers=spec["execution_priority"]["tiers"]
    if [j["execution_order"] for j in jobs]!=list(range(1,len(jobs)+1)):
        raise ValueError("Ledger execution order is not contiguous")
    if [j["priority_tier"] for j in jobs]!=sorted(j["priority_tier"] for j in jobs):
        raise ValueError("Priority tiers are not monotonic")
    position={j["job_id"]:j["execution_order"] for j in jobs}
    counts=Counter(j["priority_tier"] for j in jobs)
    if counts!={t["tier"]:t["jobs"] for t in tiers}:raise ValueError("Priority counts mismatch")
    for t in tiers:
        orders=[j["execution_order"] for j in jobs if j["priority_tier"]==t["tier"]]
        if (orders[0],orders[-1])!=(t["first"],t["last"]):raise ValueError("Priority range mismatch")
    edges=0
    for j in jobs:
        deps=priority_dependencies(jobs,j);edges+=len(deps)
        if any(position[d]>=position[j["job_id"]] for d in deps):
            raise ValueError("Priority order violates prerequisites: "+j["job_id"])
        if j["phase"]=="heldout" and j["priority_tier"]!=tiers[-1]["tier"]:
            raise ValueError("Heldout must be last")
    if edges!=spec["execution_priority"]["dependency_edges"]:raise ValueError("Dependency count mismatch")

def prepare_priority_artifacts(jobs,spec,root,j,prepared):
    """Generate only the proofs needed by the next job, once per invocation.
    Failed source runs remain explicit; execute() enforces existing scientific gates.
    No proof is fitted using main or heldout outcomes.
    """
    group=group_of(j)
    if (j["detector_policy"]!="off" or j["phase"]=="heldout") and ("calibration",group) not in prepared:
        cohort=[x for x in jobs if x.get("calibration_role") and group_of(x)==group]
        if len(cohort)==3 and all(verified(root,x) is not None for x in cohort):
            fit_group(jobs,spec,root,group)
        elif calibration_path(root,j).exists():
            raise ValueError("Existing calibration has incomplete source evidence: "+group)
        prepared.add(("calibration",group))
    if j.get("budget_key") and ("budget",j["budget_key"]) not in prepared:
        fit_budget(jobs,root)
        prepared.add(("budget",j["budget_key"]))
    if j.get("q_role") in {"audit","main"} and ("q_fit","all") not in prepared:
        fit_q(jobs,root);prepared.add(("q_fit","all"))
    if j.get("q_role")=="main" and ("q_audit","all") not in prepared:
        audit_q(jobs,root);prepared.add(("q_audit","all"))
    if j.get("requires_competence") and ("competence","all") not in prepared:
        fit_competence(jobs,root);prepared.add(("competence","all"))

def run_priority(jobs,spec,root,data_root,device,allow_infra_retry,include_heldout,
                 through_tier=None,through_order=None):
    failures=[];prepared=set();last_tier=None
    for j in jobs:
        tier=j["priority_tier"];order=j["execution_order"]
        if through_tier is not None and tier>through_tier:break
        if through_order is not None and order>through_order:break
        if j["phase"]=="heldout" and not include_heldout:continue
        if tier!=last_tier:
            if last_tier is not None:
                print("PRIORITY TIER",last_tier,"complete; report",report(jobs,root),flush=True)
            print("PRIORITY TIER",tier,"starting",flush=True);last_tier=tier
        prepare_priority_artifacts(jobs,spec,root,j,prepared)
        status=execute(j,spec,root,data_root,device,allow_infra_retry)
        print(f'{order}/{len(jobs)} T{tier} {j["job_id"]} {status}',flush=True)
        if status!="VERIFIED_COMPLETE":failures.append(j["job_id"])
    print(report(jobs,root),flush=True)
    return int(bool(failures))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("preflight","all","fit","budget","report","passive",*PHASES),default="preflight")
    p.add_argument("--job-id")
    p.add_argument("--block",help="Execute only this block; dependencies must already be ready")
    p.add_argument("--output-root",type=Path,default=ROOT/"results/followup_20261201_focused")
    p.add_argument("--data-root",type=Path,default=ROOT/"data")
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="auto")
    p.add_argument("--retry-infrastructure",action="store_true")
    p.add_argument("--include-heldout",action="store_true",help="Explicitly authorize frozen single-seed heldout assessment; not confirmatory")
    p.add_argument("--list-order",action="store_true",help="Print all frozen job positions and tiers; no training")
    p.add_argument("--through-tier",type=int,choices=range(1,7),help="Optional stop after this priority tier; default all")
    p.add_argument("--through-order",type=int,help="Optional stop after this global job position; default all")
    a=p.parse_args(); root=a.output_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    jobs,spec=load_plan()
    if a.list_order:
        for j in jobs:print(f'{j["execution_order"]:04d} T{j["priority_tier"]} {j["phase"]} {j["job_id"]}')
        return 0
    if (a.through_tier is not None or a.through_order is not None) and (a.phase!="all" or a.job_id or a.block):p.error("Priority cutoffs require --phase all without --job-id or --block")
    if a.through_order is not None and not 1<=a.through_order<=len(jobs):p.error("Order outside ledger")
    if a.phase=="preflight": print(json.dumps(preflight(jobs,spec),indent=2));return 0
    if a.phase=="fit": fit(jobs,spec,root);return 0
    if a.phase=="budget": fit_budget(jobs,root);return 0
    if a.phase=="report": print(report(jobs,root));return 0
    if a.phase=="passive": passive_report(jobs,root);return 0
    if a.block and a.phase=="all":
        p.error("--block requires an explicit execution phase")
    if a.block and a.block not in spec["counts"]:
        p.error("Unknown block")
    if a.phase=="heldout" and not a.include_heldout:p.error("Heldout requires --include-heldout")
    if a.job_id:
        matches=[j for j in jobs if j["job_id"]==a.job_id and a.phase in ("all",j["phase"])]
        if len(matches)!=1: raise ValueError("Unknown or wrong-phase job")
        if matches[0]["phase"]=="heldout" and not a.include_heldout:p.error("Heldout requires --include-heldout")
        status=execute(matches[0],spec,root,a.data_root.resolve(),a.device,a.retry_infrastructure)
        print(status);return int(status!="VERIFIED_COMPLETE")
    print(json.dumps(preflight(jobs,spec)))
    if a.phase=="all":
        status=run_priority(jobs,spec,root,a.data_root.resolve(),a.device,a.retry_infrastructure,a.include_heldout,a.through_tier,a.through_order)
        if a.through_tier is None and a.through_order is None:passive_report(jobs,root)
        return status
    failures=[]
    for phase in (a.phase,):
        if phase=="heldout" and not a.include_heldout:continue
        for j in jobs:
            if j["phase"]!=phase or (a.block and j["block"]!=a.block): continue
            status=execute(j,spec,root,a.data_root.resolve(),a.device,a.retry_infrastructure)
            print(j["job_id"],status,flush=True)
            if status!="VERIFIED_COMPLETE": failures.append(j["job_id"])
        if phase=="calibration": fit(jobs,spec,root)
        if phase=="development": fit_budget(jobs,root); fit_q(jobs,root)
        if phase=="closed_loop":fit_competence(jobs,root)
        if phase=="q_audit":audit_q(jobs,root)
    print(report(jobs,root))
    return int(bool(failures))

if __name__=="__main__": raise SystemExit(main())
