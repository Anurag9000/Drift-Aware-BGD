#!/usr/bin/env python3
"""Collect verified Track B evidence and run the declared auxiliary roster.

Never changes a training artifact, never reads held-out outcomes to tune a
learner, never treats failure/missing evidence as a zero-valued outcome.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from track_b_fleet import ROOT, LEDGER, atomic, sha, read_jobs, load_fleet, remote, resolve_binding

AUX=ROOT/"configs/track_b/auxiliary_jobs.json"


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)


def condition(cfg):
    c=copy.deepcopy(cfg)
    for k in ("seed","device","output_dir","checkpoint_interval"):c.pop(k,None)
    for k in ("training_seed","transformation_seed"):c["stream"].pop(k,None)
    return c


def normalized(cfg,runner):
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.vbs_experiment import VBSRunConfig
    c=(RunConfig if runner=="bgd" else VBSRunConfig).from_dict(cfg).as_dict()
    for k in ("device","output_dir"):c.pop(k,None)
    return canonical(c)


def number(v):
    return v if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) else None


def recorded_summary_sha256(result):
    """Read the summary hash from ordinary or independently revalidated state."""
    if not isinstance(result, dict):
        return None
    direct = result.get("summary_sha256")
    if isinstance(direct, str) and direct:
        return direct
    nested = result.get("result")
    if isinstance(nested, dict):
        value = nested.get("summary_sha256")
        if isinstance(value, str) and value:
            return value
    return None


def metrics(record):
    s=record["summary"];ret=s.get("retention",{})
    out={k:number(s.get(k)) for k in ("mean_prequential_nll","mean_prequential_accuracy",
         "mean_prequential_brier","final_mean_brier","final_mean_ece","wall_seconds",
         "training_backwards","training_forwards","prediction_forwards","evaluation_forwards","evidence_forwards")}
    out.update({k:number(ret.get(k)) for k in ("mean_retention_auc","mean_final_forgetting","final_mean_accuracy_seen")})
    if record["runner"]=="vbs":
        out["wall_seconds"]=number(s.get("wall_seconds_this_invocation"))
        held=s.get("heldout",[])
        vals=[number(x.get("accuracy")) for x in held if isinstance(x,dict)]
        if vals and all(x is not None for x in vals):
            out["final_mean_accuracy_seen"]=statistics.mean(vals)
    return out


def descriptive(values):
    v=[x for x in values if x is not None]
    return {"n":len(v),"mean":statistics.mean(v) if v else None,
            "median":statistics.median(v) if v else None,
            "std":statistics.stdev(v) if len(v)>1 else None,
            "minimum":min(v) if v else None,"maximum":max(v) if v else None}


def aggregate(jobs,states,records):
    # Group scientific conditions, split, source and actual execution protocol.
    # Historical and new fingerprints are never silently pooled.
    groups=defaultdict(list);rows=[];pairs=[]
    for jid,j in jobs.items():
        s=states[jid];r=records.get(jid)
        evidence_scope=s.get("evidence_scope") or "registered"
        row={"job_id":jid,"block":j["block"],"runner":j["runner"],"state":s["state"],
             "seed":j["config"]["seed"],"reason":s.get("reason"),
             "evidence_scope":evidence_scope,
             "source_fingerprint":r["manifest"].get("code_fingerprint") if r else None,
             "summary_sha256":r.get("summary_sha256") if r else None}
        if r:
            row.update(metrics(r))
            k=canonical({"block":j["block"],"runner":j["runner"],"eval_split":j["eval_split"],
                         "evidence_scope":evidence_scope,
                         "condition":condition(r["manifest"]["config"]),
                         "source_fingerprint":row["source_fingerprint"]})
            groups[k].append(row)
        rows.append(row)
        ref=j.get("reference_id")
        if ref and r and ref in records:
            a,b=r,records[ref]
            ca,cb=a["manifest"]["config"],b["manifest"]["config"]
            paired=all(ca["stream"].get(k)==cb["stream"].get(k) for k in
                    ("name","training_seed","transformation_seed","total_steps","num_domains","batch_size","transition_steps"))
            ma,mb=metrics(a),metrics(b)
            reference_scope=states[ref].get("evidence_scope") or "registered"
            pairs.append({"job_id":jid,"reference_id":ref,"same_declared_stream":paired,
                          "same_source":a["manifest"].get("code_fingerprint")==b["manifest"].get("code_fingerprint"),
                          "evidence_scope":evidence_scope,
                          "reference_evidence_scope":reference_scope,
                          "same_evidence_scope":evidence_scope==reference_scope,
                          "differences":{k:ma[k]-mb[k] for k in ma if ma[k] is not None and mb.get(k) is not None},
                          "interpretation":("exploratory because at least one result has a waived gate; do not use as confirmatory evidence"
                              if evidence_scope!="registered" or reference_scope!="registered"
                              else "descriptive; comparisons with mismatched stream or source are not paired confirmatory evidence")})
    grouped=[{"condition":json.loads(k),"verified_n":len(v),
              "metrics":{m:descriptive([x.get(m) for x in v]) for m in metrics(records[v[0]["job_id"]])}}
             for k,v in sorted(groups.items())]
    return {"schema":"track-b-aggregate-v1","logical_jobs":len(jobs),"verified_collected":len(records),
            "state_counts":dict(Counter(s["state"] for s in states.values())),
            "per_block_states":{b:dict(Counter(states[j]["state"] for j in jobs if jobs[j]["block"]==b))
                                for b in sorted({j["block"] for j in jobs.values()})},
            "seed_level":rows,"condition_summaries":grouped,"reference_contrasts":pairs,
            "inference":"Descriptive; retain all failures and missing states. No multiplicity-adjusted confirmatory claims."}


def adaptation(jobs,records,deps):
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.schedule import make_schedule
    from drift_aware_bgd.metrics import adaptation_delay_metrics
    if not all(x in records for x in deps):
        return {"status":"BLOCKED","missing":[x for x in deps if x not in records]}
    targets={};references={}
    for jid in deps:
        r=records[jid];c=RunConfig.from_dict(r["manifest"]["config"])
        d=c.stream.stationary_domain
        acc=r["evaluations"][-1]["accuracies"][d]
        targets[d]=.9*acc;references[d]=r
    results=[];excluded=[]
    for jid,r in records.items():
        if jobs[jid]["block"]!="B01":continue
        cfg=RunConfig.from_dict(r["manifest"]["config"])
        ref=references[0];rc=RunConfig.from_dict(ref["manifest"]["config"])
        ok=cfg.model==rc.model and cfg.bgd==rc.bgd and cfg.stream.name==rc.stream.name and cfg.stream.severity==rc.stream.severity
        ok &= all(getattr(cfg.stream,k)==getattr(rc.stream,k) for k in ("training_seed","transformation_seed","num_domains","batch_size","validation_size","max_eval_examples"))
        ok &= r["manifest"]["dataset_fingerprints"]==ref["manifest"]["dataset_fingerprints"]
        ok &= r["manifest"]["evaluation_split"]==ref["manifest"]["evaluation_split"]
        ok &= r["manifest"]["code_fingerprint"]==ref["manifest"]["code_fingerprint"]
        if not ok:
            excluded.append(jid);continue
        results.append({"job_id":jid,"events":adaptation_delay_metrics(r["evaluations"],make_schedule(cfg.stream).transitions(),targets,tolerance=0.)})
    return {"status":"EVALUATED" if results else "INCONCLUSIVE","targets":targets,"reference_jobs":deps,
            "reference_summary_sha256":{j:records[j]["summary_sha256"] for j in deps},
            "eligible_results":results,"excluded_incompatible":excluded,
            "scope":"Only exact compatible strong 9711 environment and independent stationary initialization. Not a universal target."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fleet",required=True);p.add_argument("--state",required=True)
    p.add_argument("--output",default="results/track_b_analysis")
    a=p.parse_args();fleet=load_fleet(a.fleet);hosts={h["name"]:h for h in fleet["hosts"]}
    jobs=read_jobs();state=json.loads(Path(a.state).read_text())
    if state["ledger_sha256"]!=sha(LEDGER) or set(state["jobs"])!=set(jobs):raise ValueError("Controller ledger mismatch")
    states=state["jobs"];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    records={};errors={}
    def request(jid,action):
        s=states[jid];j=jobs[jid]
        if s["state"]!="VERIFIED_COMPLETE":raise ValueError("Job not verified")
        return remote(hosts[s["host"]],action,payload={"job":j,"run_dir":s["result"]["run_dir"]},timeout=None)
    for jid,s in states.items():
        if s["state"]!="VERIFIED_COMPLETE":continue
        try:
            cache=out/"runs"/(jid+".json")
            r=json.loads(cache.read_text()) if cache.exists() else request(jid,"collect")
            expected_summary = recorded_summary_sha256(s.get("result"))
            if not expected_summary:
                raise ValueError("Verified controller state is missing its summary checksum")
            if r["job_id"]!=jid or r["summary_sha256"]!=expected_summary or not r["audit"]["valid"]:
                raise ValueError("Receipt mismatch")
            expected,_=resolve_binding(jobs[jid],states)
            if normalized(expected["config"],jobs[jid]["runner"])!=normalized(r["manifest"]["config"],jobs[jid]["runner"]):
                raise ValueError("Collected configuration differs from ledger")
            split=r["manifest"].get("evaluation_split",r["manifest"].get("eval_split"))
            if split!=jobs[jid]["eval_split"]:raise ValueError("Split mismatch")
            records[jid]=r;atomic(cache,r)
        except Exception as e:errors[jid]=str(e)
    agg=aggregate(jobs,states,records);agg["collection_errors"]=errors;atomic(out/"aggregate.json",agg)
    fields=sorted({k for r in agg["seed_level"] for k in r})
    with (out/"seed_level.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(agg["seed_level"])
    roster=json.loads(AUX.read_text());status={}
    def execute(aux,fn):
        jid=aux["job_id"];missing=[d for d in aux.get("depends_on",[]) if d not in records]
        if missing and jid!="A08-historical-inference":
            report={"status":"BLOCKED","missing_verified_dependencies":missing}
        else:
            try:report=fn(aux)
            except Exception as e:report={"status":"INCONCLUSIVE","reason":str(e)}
        atomic(out/"auxiliary"/(jid+".json"),report)
        status[jid]=report.get("status","EVALUATED")
    toy_cache=None
    def toys(aux):
        nonlocal toy_cache
        if toy_cache is None:
            from drift_aware_bgd.track_b_toys import run_all_toys
            toy_cache=run_all_toys()
        if aux["job_id"]=="A01-exact-bayes":return {"status":"EVALUATED",**toy_cache}
        return {"status":"EVALUATED","fundamental_limits":toy_cache["fundamental_limits"],
                "repeated_data":toy_cache["repeated_data"],
                "scope":"Analytical reference only; no neural offline joint model claimed"}
    def passive(aux):
        from drift_aware_bgd.track_b_passive import run_passive
        roles=defaultdict(list)
        for j in aux["depends_on"]:roles[jobs[j]["cohort_role"]].append(records[j])
        return {"status":"EVALUATED",**run_passive(roles)}
    def probes(aux):
        # Choose by fixed block, rate and seed order, not observed accuracy.
        selected={};missing=[]
        for b in ("B01","B02","B04","B05","B12"):
            for rate in (0,200,3200):
                cand=sorted(j for j in jobs if jobs[j]["block"]==b and jobs[j]["runner"]=="bgd" and
                            jobs[j]["config"]["stream"].get("transition_steps")==rate)
                if not cand:continue
                j=cand[0]
                if j not in records:missing.append(j);continue
                try:selected[j]=request(j,"checkpoint-probe")
                except Exception as e:selected[j]={"status":"INCONCLUSIVE","reason":str(e)}
        return {"status":"EVALUATED" if selected and not missing and not any(x.get("status")=="INCONCLUSIVE" for x in selected.values()) else "PARTIAL",
                "fixed_selection":selected,"missing":missing}
    def recurrence(aux):
        result={j:{k:records[j]["summary"].get(k) for k in ("recurrence","transient_recovery","multi_excursion_recovery")}
                for j in records if jobs[j]["block"]=="B01"}
        pairs=[]
        for j,r in records.items():
            if jobs[j]["block"]!="B06":continue
            ref=jobs[j]["reference_id"]
            if ref not in records:continue
            clean=records[ref]
            if r["manifest"]["dataset_fingerprints"]!=clean["manifest"]["dataset_fingerprints"]:continue
            a={x["step"]:x["accuracies"][0] for x in r["evaluations"]}
            b={x["step"]:x["accuracies"][0] for x in clean["evaluations"]}
            pairs.append({"job_id":j,"reference":ref,"accuracy_difference_by_step":[{"step":t,"difference":a[t]-b[t]} for t in sorted(a.keys()&b.keys())],
                          "realized_corrupted_labels":sum(x.get("track_b_corrupted_labels") or 0 for x in r["environment"])})
        return_pairs=[]
        for jid,events in result.items():
            r=records[jid];cfg=r["manifest"]["config"]
            ref=next((j for j in records if jobs[j]["block"]=="B13" and
                      records[j]["manifest"]["config"]["seed"]==cfg["seed"]),None)
            if ref is None:continue
            clean=records[ref];cc=clean["manifest"]["config"]
            if (r["manifest"]["dataset_fingerprints"]!=clean["manifest"]["dataset_fingerprints"] or
                r["manifest"]["code_fingerprint"]!=clean["manifest"]["code_fingerprint"] or
                canonical(cfg["model"])!=canonical(cc["model"]) or canonical(cfg["bgd"])!=canonical(cc["bgd"]) or
                any(cfg["stream"].get(k)!=cc["stream"].get(k) for k in ("name","num_domains","training_seed","transformation_seed","severity","batch_size","max_eval_examples"))):
                continue
            fresh={x["step"]:x["accuracies"][0] for x in clean["evaluations"]}
            for e in events.get("recurrence") or []:
                if not e["returning_domain"] or e["destination"]!=0:continue
                start=e["return_start"];end=e["window_end"]
                samples=[{"elapsed_updates":x["step"]-start,"return_accuracy":x["accuracies"][0],
                          "fresh_accuracy":fresh[x["step"]-start],
                          "difference":x["accuracies"][0]-fresh[x["step"]-start]}
                         for x in r["evaluations"] if start<x["step"]<=end and x["step"]-start in fresh]
                return_pairs.append({"job_id":jid,"reference":ref,"return_event":e["transition"],
                                     "accuracy_before_return":e["accuracy_before_return"],"matched_samples":samples})
        return {"status":"EVALUATED" if result else "INCONCLUSIVE","recurrence_transient":result,"corruption_clean_pairs":pairs,
                "return_vs_fresh_domain0":return_pairs,
                "scope":"Return-before vs return-window; exact compatible fresh controls where available, matched elapsed updates not exposure. No universal or unpaired savings claim."}
    def paper(aux):
        reports={}
        for j in aux["depends_on"]:
            if j in records:
                try:reports[j]=request(j,"paper-inference")
                except Exception as e:reports[j]={"status":"INCONCLUSIVE","reason":str(e)}
        return {"status":"EVALUATED" if len(reports)==len(aux["depends_on"]) and not any(r.get("status")=="INCONCLUSIVE" for r in reports.values()) else "PARTIAL","reports":reports}
    def profiles(aux):
        evidence=Path(a.state).with_name("profile_receipts.json")
        return {"status":"EVALUATED" if evidence.exists() else "BLOCKED","receipts":json.loads(evidence.read_text()) if evidence.exists() else []}
    funcs={"A01-exact-bayes":toys,"A02-passive-detection":passive,"A03-checkpoint-probes":probes,
           "A04-recurrence":recurrence,"A05-adaptation-targets":lambda x:adaptation(jobs,records,x["depends_on"]),
           "A06-aggregate":lambda x:{"status":"EVALUATED","aggregate":"aggregate.json"},
           "A07-foundational-limits":toys,"A08-historical-inference":paper,"A09-profile":profiles,"A10-offline-references":toys}
    for aux in roster:execute(aux,funcs[aux["job_id"]])
    report={"ledger_sha256":sha(LEDGER),"auxiliary_ledger_sha256":sha(AUX),"collection_errors":errors,
            "auxiliary_status":status,"training_states":agg["state_counts"],"verified_collected":len(records)}
    atomic(out/"completion.json",report);print(json.dumps(report,indent=2))
    if errors or any(s!="EVALUATED" for s in status.values()) or any(s["state"] not in {"VERIFIED_COMPLETE","SCIENTIFIC_FAILURE"} for s in states.values()):raise SystemExit(2)


if __name__=="__main__":main()
