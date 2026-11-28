#!/usr/bin/env python3
"""Select a detector startup warmup from disjoint validation-only traces."""
from __future__ import annotations
import argparse, hashlib, json, statistics, tempfile
from pathlib import Path
from dataclasses import replace
from drift_aware_bgd.config import DetectorConfig, RunConfig
from drift_aware_bgd.proposal_calibration import fit_cusum_calibration, stationary_reference_protocol
from drift_aware_bgd.proposal_thresholds import (DEFAULT_HIGHS, DEFAULT_KAPPAS,
    fit_disjoint_cusum_thresholds, replay_stationary_alarm_rate)
from drift_aware_bgd.provenance import source_fingerprint
from drift_aware_bgd.seed_splits import assert_reserved_seed_separation
from select_bc_detector import read_reference, score_candidate, meets_ratewise_recall

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_stationary_holdouts(paths, protocol, fingerprint, normalizer_seeds):
    runs=[]; sources=[]; used=set(normalizer_seeds)
    for dirname in paths:
        root=Path(dirname); manifest=json.loads((root/"manifest.json").read_text())
        cfg=RunConfig.from_dict(manifest["config"]); summary=json.loads((root/"summary.json").read_text())
        if (manifest.get("config_digest")!=cfg.digest() or
            manifest.get("code_fingerprint")!=fingerprint or
            manifest.get("status")!="completed" or summary.get("status")!="completed" or
            summary.get("completed_steps")!=cfg.stream.total_steps or
            manifest.get("evaluation_split")!="validation" or
            stationary_reference_protocol(cfg)!=protocol or
            cfg.stream.scenario not in {"stationary","stationary_chunks"} or
            cfg.diffusion.mode!="none" or cfg.detector.mode!="proposal_cusum" or
            cfg.detector.enabled or cfg.bgd.backend!="original" or cfg.bgd.optimizer!="bgd"):
            raise ValueError(f"Invalid stationary threshold-validation source: {root}")
        seed=int(cfg.seed); train=int(cfg.stream.training_seed)
        assert_reserved_seed_separation(seed,train,role="detector_threshold")
        if seed in {41,42,43,44,45} or train in {41,42,43,44,45} or seed in used or train in used:
            raise ValueError("Normalizer and threshold-validation seeds must be disjoint")
        used.update((seed,train))
        path=root/"prequential.jsonl"; rows=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        if len(rows)!=cfg.stream.total_steps or any(r.get("step")!=i for i,r in enumerate(rows,1)):
            raise ValueError(f"Incomplete threshold-validation trace: {path}")
        runs.append(rows)
        sources.append({"run_dir":str(root.resolve()),"seed":seed,"training_seed":train,
            "config_digest":manifest["config_digest"],"code_fingerprint":fingerprint,
            "trace_sha256":sha(path)})
    return runs,sources

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--normalizer",type=Path,required=True)
    p.add_argument("--threshold-run-dir",type=Path,nargs="+",required=True)
    p.add_argument("--drift-fit",type=Path,nargs=3,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--warmup-grid",type=int,nargs="+",default=[200,500,800,1000,1200,1500,1800,2000])
    p.add_argument("--min-fit-recall-per-rate",type=float,default=.5)
    p.add_argument("--target-fpr",type=float,default=1.)
    p.add_argument("--max-active-fraction",type=float,default=.05)
    p.add_argument("--selection-output",type=Path,required=True)
    a=p.parse_args()
    if len(a.threshold_run_dir) < 3:
        p.error("at least 3 independent stationary threshold holdout runs are required")
    fingerprint=source_fingerprint()
    with tempfile.TemporaryDirectory(prefix="bc-warmup-fit-") as td:
        raw=fit_cusum_calibration([str(a.normalizer)],str(Path(td)/"normalizer.json"),min_observations=500)
    if raw.get("code_fingerprint")!=fingerprint: raise ValueError("Normalizer source fingerprint changed")
    norm_manifest=json.loads((a.normalizer/"manifest.json").read_text())
    ncfg=RunConfig.from_dict(norm_manifest["config"])
    normalizer_seeds={int(ncfg.seed),int(ncfg.stream.training_seed)}
    threshold_runs,threshold_sources=read_stationary_holdouts(
        a.threshold_run_dir,raw["stationary_reference_protocol"],fingerprint,normalizer_seeds)
    protocol=raw["stationary_reference_protocol"]
    fit=[read_reference(x,fingerprint,protocol["bgd"],protocol["model"]) for x in a.drift_fit]
    rates={x[0].stream.transition_steps for x in fit}
    if rates!={0,200,3200}: raise ValueError("Drift-fit sources must cover R0, R200, R3200")
    policy=dict(raw["signal_policy"]); base0=DetectorConfig(**policy)
    qualified=[]; tested=0; stationary_feasible=0
    for warmup in sorted(set(a.warmup_grid)):
        if warmup<0: raise ValueError("Warmup values must be nonnegative")
        base=replace(base0,warmup_steps=warmup,calibration=raw["calibration"],
                     mode="proposal_cusum",enabled=True)
        for kappa in DEFAULT_KAPPAS:
            for high in DEFAULT_HIGHS:
                tested+=1
                cfg=replace(base,cusum_kappa=float(kappa),cusum_high=float(high),thresholds_calibrated=False)
                stat=[replay_stationary_alarm_rate(run,cfg) for run in threshold_runs]
                eligible=sum(x["eligible_steps"] for x in stat)
                fpr=sum(x["alarms"] for x in stat)*1000./eligible
                active=sum(x["active_steps"] for x in stat)/eligible
                if fpr>a.target_fpr or active>a.max_active_fraction: continue
                stationary_feasible+=1
                candidate={"cusum_kappa":float(kappa),"cusum_low":base.cusum_low,
                           "cusum_high":float(high),"false_alarms_per_1000":fpr,
                           "active_fraction":active}
                fit_score=score_candidate(candidate,base,fit)
                if meets_ratewise_recall(fit_score,a.min_fit_recall_per_rate):
                    qualified.append({"warmup_steps":warmup,"candidate":candidate,
                        "stationary_false_alarms_per_1000":fpr,
                        "stationary_active_fraction":active,"fit_score":fit_score})
    if not qualified:
        raise RuntimeError("No warmup/threshold candidate meets stationary and per-rate drift-fit gates")
    qualified.sort(key=lambda x:(-x["fit_score"]["macro_recall"],
        x["fit_score"]["normalized_mean_detected_delay"],
        x["stationary_false_alarms_per_1000"],x["stationary_active_fraction"],
        x["warmup_steps"],x["candidate"]["cusum_kappa"],x["candidate"]["cusum_high"]))
    chosen=qualified[0]; warmup=chosen["warmup_steps"]
    policy["warmup_steps"]=warmup
    base=DetectorConfig(**policy)
    threshold=fit_disjoint_cusum_thresholds(threshold_runs,raw["calibration"],base,
        target_false_alarms_per_1000=a.target_fpr,
        max_stationary_active_fraction=a.max_active_fraction)
    threshold["sources"]=threshold_sources
    raw["signal_policy"]=policy
    raw["threshold_calibration"]=threshold
    raw["warmup_selection_provenance"]={
        "schema":"bc-validation-warmup-selection-v1","validation_only":True,
        "source_fingerprint":fingerprint,"warmup_grid":sorted(set(a.warmup_grid)),
        "threshold_grid":{"kappa":list(DEFAULT_KAPPAS),"high":list(DEFAULT_HIGHS)},
        "target_false_alarms_per_1000":a.target_fpr,
        "max_stationary_active_fraction":a.max_active_fraction,
        "minimum_fit_recall_per_rate":a.min_fit_recall_per_rate,
        "candidate_count_tested":tested,"stationary_feasible_count":stationary_feasible,
        "fit_qualified_count":len(qualified),"selected":chosen,
        "normalizer_source":str(a.normalizer.resolve()),
        "threshold_sources":threshold_sources,
        "drift_fit_sources":[{"run_dir":str(x[3].resolve()),"trace_sha256":sha(x[3]/"prequential.jsonl")} for x in fit],
        "selection_rule":"max macro recall, then minimum normalized delay, then stationary FPR, occupancy, warmup, kappa, high"}
    payload=json.dumps(raw,sort_keys=True,indent=2,allow_nan=False)+"\n"
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists() and a.output.read_text()!=payload: raise ValueError("Calibration artifact changed; use a new output path")
    if not a.output.exists(): a.output.write_text(payload)
    receipt={"schema":"bc-validation-warmup-selection-receipt-v1",
      "source_fingerprint":fingerprint,"selected_warmup_steps":warmup,
      "selected_candidate":chosen["candidate"],"fit_score":chosen["fit_score"],
      "stationary_false_alarms_per_1000":chosen["stationary_false_alarms_per_1000"],
      "stationary_active_fraction":chosen["stationary_active_fraction"],
      "candidate_count_tested":tested,"stationary_feasible_count":stationary_feasible,
      "fit_qualified_count":len(qualified),"calibration_sha256":hashlib.sha256(payload.encode()).hexdigest()}
    a.selection_output.parent.mkdir(parents=True,exist_ok=True)
    a.selection_output.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)
if __name__=="__main__": main()
