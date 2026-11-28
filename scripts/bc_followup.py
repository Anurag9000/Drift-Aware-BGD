#!/usr/bin/env python3
"""Source-matched, post-core H4 and passive-detector B/C follow-up suite.

10 jobs, one scientific seed, B512 summed-loss BGD. Uses ONLY the frozen
calibration and closed-loop safety proof from the core B/C v5 campaign.
Does not claim causal superiority of persistence over an independently
calibrated instantaneous detector: that comparison still needs its own audit.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import subprocess
import sys

from bc_rerun import (Campaign, DEFAULT_RESULTS, BATCH, RESEARCH_SEED,
                      REFERENCE_BATCH, REFERENCE_STD_INIT,
                      REFERENCE_MEAN_ETA, CAMPAIGN_MEAN_ETA)
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.provenance import source_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def catalog():
    jobs=[{"name":"h4_passive_R200","scenario":"balanced","rate":200,
           "steps":20000,"method":"none","active":True,"overrides":{}}]
    for pulse in (10,50,200):
        for method in ("none","proposal_selective"):
            jobs.append({"name":f"h4_pulse{pulse}_{method}",
                "scenario":"pulse","rate":0,"steps":20000,
                "method":method,"active":method!="none",
                "overrides":{"pulse_steps":pulse}})
    for mode in ("none","proposal_selective"):
        jobs.append({"name":f"h4_ABA_{mode}","scenario":"custom_visits",
                     "rate":200,"steps":5400,"method":mode,"active":mode!="none",
                     "overrides":{"visit_domains":[0,1,0],
                                  "visit_holds":[2000,1000,2000]}})
    jobs.append({"name":"h4_stationary_chunks_selective",
                 "scenario":"stationary_chunks","rate":0,"steps":20000,
                 "method":"proposal_selective","active":True,
                 "overrides":{"chunk_steps":500}})
    if len(jobs)!=10 or len({j["name"] for j in jobs})!=10:
        raise AssertionError("H4 follow-up catalog must have ten distinct conditions")
    return jobs


def freeze_plan(camp):
    records=catalog()
    plan={"schema":"bc-postcore-h4-b512-sum-v4-stable-mean",
          "source_fingerprint":source_fingerprint(),
          "batch_size":BATCH,"gradient_reduction":"sum",
          "reference_batch_size":REFERENCE_BATCH,
          "bgd_hyperparameters":{
              "std_init":REFERENCE_STD_INIT*REFERENCE_BATCH/BATCH,
              "mean_eta":CAMPAIGN_MEAN_ETA,
              "mean_update_scale_vs_reference":
                  (REFERENCE_STD_INIT*REFERENCE_BATCH/BATCH)**2*
                  CAMPAIGN_MEAN_ETA*BATCH/
                  (REFERENCE_STD_INIT**2*REFERENCE_BATCH*REFERENCE_MEAN_ETA),
              "mc_samples":10,"backend":"original"},
          "research_seed":RESEARCH_SEED,
          "jobs":records,
          "no_independent_instantaneous_controller_claim":True}
    path=camp.root/"h4_followup_plan.json"
    data=json.dumps(plan,sort_keys=True,indent=2)+"\n"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.read_text()!=data:
        raise RuntimeError("Frozen H4 plan changed")
    if not path.exists():
        path.write_text(data)
    return records


def execute_job(camp, job):
    active=job["active"]
    cfg=camp.build(job["name"], RESEARCH_SEED, rate=job["rate"],
                   scenario=job["scenario"],steps=job["steps"],
                   detector="proposal_cusum" if active else "off")
    cfg["stream"].update(job["overrides"])
    RunConfig.from_dict(cfg)
    config_path=camp.freeze_config(job["name"],cfg)
    flags=[]
    if active:
        flags=["--cusum-calibration",str(camp.evidence/"rate_cusum.json"),
               "--cusum-audit",str(camp.evidence/"stationary_audit.json"),
               "--closed-loop-audit",str(camp.evidence/"closed_loop.json"),
               "--method",job["method"]]
    camp.call("ensure-run","--config",config_path,"--device",camp.device,
              "--eval-split","validation",*flags)
    camp.call("validate",camp.runs/job["name"])


def analyze(camp):
    records=freeze_plan(camp)
    plan=json.loads((camp.root/"h4_followup_plan.json").read_text())
    expected_bgd=plan["bgd_hyperparameters"]
    results=[]
    for job in records:
        name=job["name"]
        root=camp.runs/name
        validity=validate_run(root)
        if not validity.get("valid") or not validity.get("source_code_matches_current"):
            raise RuntimeError(f"Invalid H4 result: {name}")
        manifest=json.loads((root/"manifest.json").read_text())
        report=json.loads((root/"summary.json").read_text())
        cfg=RunConfig.from_dict(manifest["config"])
        if (cfg.bgd.gradient_reduction!="sum" or cfg.stream.batch_size!=512 or
                cfg.diffusion.mode!=job["method"] or
                cfg.bgd.std_init!=expected_bgd["std_init"] or
                cfg.bgd.mean_eta!=expected_bgd["mean_eta"] or
                cfg.bgd.mc_samples!=expected_bgd["mc_samples"] or
                cfg.bgd.backend!=expected_bgd["backend"] or
                manifest.get("code_fingerprint")!=source_fingerprint() or
                report["retention"].get("final_forgetting_definition")!=
                 "eq20_peak_after_acquisition_minus_final"):
            raise ValueError(f"Different source/method or missing Eq20 for {name}")
        results.append({
            "name":name,"scenario":job["scenario"],"method":job["method"],
            "nll":report["mean_prequential_nll"],
            "retention_auc":report["retention"]["mean_retention_auc"],
            "forgetting_eq20":report["retention"]["mean_final_forgetting"],
            "cumulative_q":report["posterior"]["cumulative_diffusion"],
            "detector_recall":report["detection"]["recall"],
            "unmatched_alarms":report["detection"]["false_alarms"],
            "transient_recovery":report["transient_recovery"],
            "multi_excursion_recovery":report["multi_excursion_recovery"],
        })
    document={
        "schema":"bc-postcore-h4-descriptive-v1",
        "status":"ten_completed_validated_no_persistence_superiority_assumed",
        "n_research_realizations":1,"n_runs":10,
        "missing_claims":[
            "Policy-specific independently active-audited instantaneous comparator",
            "Multi-seed statistical confirmation",
            "Independent frozen held-out test generalization",
        ],
        "results":results,
    }
    destination=camp.root/"analysis"/"h4_followup.json"
    destination.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(document,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if destination.exists() and destination.read_text()!=payload:
        raise RuntimeError("H4 report changed; do not overwrite earlier result")
    if not destination.exists():
        destination.write_text(payload)
    print(json.dumps({"status":document["status"],"report":str(destination)},indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("plan","run","analyze","status"))
    ap.add_argument("--root",type=Path,default=DEFAULT_RESULTS)
    ap.add_argument("--device",choices=("cuda","cpu","auto"),default="cuda")
    args=ap.parse_args()
    camp=Campaign(args.root,args.device)
    if args.action=="plan":
        for item in freeze_plan(camp): print(item)
    elif args.action=="status":
        for item in catalog():
            completed=(camp.runs/item["name"]/"summary.json").is_file()
            print("COMPLETE" if completed else "PENDING",item["name"])
    elif args.action=="analyze":
        analyze(camp)
    else:
        camp.freeze_plan()
        camp._require_proofs()
        # H4 requires a genuinely operational adaptive treatment. The
        # independent core Q-budget audits must already exist.
        for rate in (0,200,3200):
            for marker in (f"constant_R{rate}_audit.json",
                           f"global_R{rate}_audit.json"):
                proof=json.loads((camp.evidence/marker).read_text())
                if proof.get("passed") is not True:
                    raise RuntimeError(f"Core matched-Q proof missing/failed: {marker}")
        for job in catalog():
            print(f"== H4 experiment {job['name']} ==",flush=True)
            execute_job(camp,job)
        analyze(camp)


if __name__=="__main__":
    main()
