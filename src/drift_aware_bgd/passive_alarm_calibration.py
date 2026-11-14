"""Frozen stationary false-alarm calibration and independent audits for passive detectors.

Calibration uses only previously committed, scientifically validated,
stationary VALIDATION prequential traces. No source-change labels enter the
detector; hidden truth is checked only to certify no environmental changes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .config import RunConfig
from .experiments import validate_run
from .provenance import source_fingerprint
from .seed_splits import assert_reserved_seed_separation


def _trace_source(path: str | Path, *, role: str) -> dict:
    root=Path(path).resolve()
    audit=validate_run(root)
    if not audit.get("valid"):
        raise ValueError(f"Unvalidated stationary detector source: {root}")
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    if manifest.get("config_digest")!=cfg.digest():
        raise ValueError("Source configuration hash mismatch")
    if cfg.stream.scenario not in {
            "stationary","stationary_chunks","stationary_noise"}:
        raise ValueError("Passive detector calibration requires stationary no-change sources")
    if manifest.get("evaluation_split")!="validation":
        raise ValueError("Test-set detector calibration is forbidden")
    if manifest.get("code_fingerprint")!=source_fingerprint():
        raise ValueError("Detector calibration belongs to different source revision")
    assert_reserved_seed_separation(cfg.seed,cfg.stream.training_seed,role=role)
    if role=="detector_threshold" and cfg.seed in {41,42,43,44,45}:
        raise ValueError("Confirmatory seeds are not calibration sources")
    trace=(root/"prequential.jsonl").read_bytes()
    rows=[json.loads(x) for x in trace.splitlines() if x.strip()]
    if (len(rows)!=cfg.stream.total_steps or
            any(row.get("step")!=i for i,row in enumerate(rows,start=1))):
        raise ValueError("Unordered stationary prequential trace")
    vals=[]
    for row in rows:
        value=float(row["prequential_nll"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite source surprise")
        vals.append(value)
    # Preserve the full learning/probabilistic protocol, dropping only
    # deliberate independent stream seeds and observed run length.
    protocol={
        "model":cfg.model.__dict__,
        "bgd":cfg.bgd.__dict__,
        "detector":cfg.detector.__dict__,
        "diffusion":cfg.diffusion.__dict__,
        "stream":{k:v for k,v in cfg.stream.__dict__.items()
                  if k not in {"total_steps","training_seed",
                               "transformation_seed"}},
        "prediction_interval":cfg.prediction_interval,
        "evaluation_interval":cfg.evaluation_interval,
    }
    return {
        "path":str(root),"seed":cfg.seed,
        "training_seed":cfg.stream.training_seed,
        "code_fingerprint":manifest["code_fingerprint"],
        "protocol":protocol,
        "steps":len(vals),"values":vals,
        "trace_sha256":hashlib.sha256(trace).hexdigest(),
    }


def _simulate(values: list[float], detector: str, threshold: float,
              parameters: dict) -> list[int]:
    if detector=="page_hinkley":
        from .passive_detectors import PageHinkley
        impl=PageHinkley(delta=parameters.get("ph_delta",.01),
                         threshold=threshold,
                         cooldown=parameters.get("cooldown",30))
    elif detector=="bocpd":
        from .bayesian_changepoint import BayesianPredictiveReset
        impl=BayesianPredictiveReset(
            hazard=parameters.get("hazard",.01),
            threshold=threshold,
            prior_mean=parameters.get("prior_mean",1.),
            prior_kappa=parameters.get("prior_kappa",1.),
            prior_alpha=parameters.get("prior_alpha",2.),
            prior_beta=parameters.get("prior_beta",1.),
            max_hypotheses=parameters.get("max_hypotheses",256),
            cooldown=parameters.get("cooldown",30))
    elif detector=="adwin":
        from .passive_detectors import ADWIN
        impl=ADWIN(delta=threshold)
    else:
        raise ValueError("Unknown passive detector type")
    return [i for i,value in enumerate(values,start=1) if impl.update(value)]


def _load_sources(dirs: list[str], *, role: str, minimum_runs: int,
                  minimum_steps: int) -> list[dict]:
    if (not dirs or len(dirs)<minimum_runs or len(set(
            str(Path(d).resolve()) for d in dirs))!=len(dirs)):
        raise ValueError("Insufficient distinct independent stationary sources")
    collected=[_trace_source(path,role=role) for path in dirs]
    if sum(x["steps"] for x in collected)<minimum_steps:
        raise ValueError("Stationary calibration has insufficient minibatches")
    if len({x["seed"] for x in collected})!=len(collected) or len({
            x["training_seed"] for x in collected})!=len(collected):
        raise ValueError("Repeated stationary initialization/data seed")
    if len({json.dumps(x["protocol"],sort_keys=True)
            for x in collected})!=1:
        raise ValueError("Incompatible stationary source model/data protocol")
    if len({x["code_fingerprint"] for x in collected})!=1:
        raise ValueError("Mixed source revisions")
    return collected


def freeze_passive_alarm_threshold(
    run_dirs: list[str], output: str, *,
    detector: str, candidates: tuple[float,...],
    parameters: dict | None=None, target_fpr: float=1.,
    minimum_runs: int=3, minimum_steps: int=3000,
) -> dict:
    """Choose a permissible candidate from independent stationary validation."""
    if detector not in {"page_hinkley","adwin","bocpd"}:
        raise ValueError("Unsupported passive-detector calibration method")
    parameters=dict(parameters or {})
    allowed={
        "page_hinkley":{"ph_delta","cooldown"},
        "adwin":set(),
        "bocpd":{"hazard","prior_mean","prior_kappa","prior_alpha",
                 "prior_beta","max_hypotheses","cooldown"},
    }[detector]
    if set(parameters)-allowed:
        raise ValueError("Unrecognized passive detector hyperparameter")
    if detector in {"adwin","bocpd"} and any(x>=1 for x in candidates):
        raise ValueError("ADWIN delta and Bayesian alarm threshold must be below one")
    if (not candidates or len(set(candidates))!=len(candidates) or
            any(isinstance(x,bool) or not isinstance(x,(float,int)) or
                not math.isfinite(x) or x<=0 for x in candidates)):
        raise ValueError("Candidate thresholds must be distinct finite positive numbers")
    if not math.isfinite(target_fpr) or target_fpr<0:
        raise ValueError("Invalid stationary false alarm budget")
    sources=_load_sources(run_dirs,role="detector_threshold",
        minimum_runs=minimum_runs,minimum_steps=minimum_steps)
    total=sum(x["steps"] for x in sources)
    results=[]
    for threshold in candidates:
        alarms=sum(len(_simulate(s["values"],detector,threshold,parameters))
                   for s in sources)
        rate=1000*alarms/total
        results.append({"threshold":float(threshold),
                        "false_alarms":alarms,
                        "false_alarms_per_1000":rate,
                        "within_budget":rate<=target_fpr})
    feasible=[x for x in results if x["within_budget"]]
    if not feasible:
        raise ValueError("No passive detector threshold met independent validation alarm budget")
    # PH and predictive-reset detectors are more sensitive at smaller
    # thresholds; ADWIN is more sensitive with larger delta.
    selected=(max if detector=="adwin" else min)(
        feasible,key=lambda x:x["threshold"])
    payload={
        "schema":"drift-bgd-passive-calibration-v1",
        "detector":detector,"parameters":parameters,
        "selected":selected,
        "candidate_results":results,
        "stationary_max_false_alarms_per_1000":target_fpr,
        "total_steps":total,"source_count":len(sources),
        "stationary_source_protocol":sources[0]["protocol"],
        "code_fingerprint":sources[0]["code_fingerprint"],
        "sources":[{k:v for k,v in s.items() if k!="values"}
                   for s in sources],
        "status":"validation_selected_not_yet_independently_audited",
    }
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as f:
        f.write(json.dumps(payload,sort_keys=True,indent=2,
                           allow_nan=False)+"\n")
    return payload


def audit_passive_alarm_threshold(
    calibration_path: str, run_dirs: list[str], output: str, *,
    minimum_runs: int=2, minimum_steps: int=2000,
) -> dict:
    raw=Path(calibration_path).read_bytes()
    calibration=json.loads(raw)
    if calibration.get("schema")!="drift-bgd-passive-calibration-v1":
        raise ValueError("Unsupported passive threshold calibration artifact")
    if calibration.get("code_fingerprint")!=source_fingerprint():
        raise ValueError("Passive alarm calibration source is stale")
    sources=_load_sources(run_dirs,role="passive_audit",
        minimum_runs=minimum_runs,minimum_steps=minimum_steps)
    if sources[0]["protocol"]!=calibration["stationary_source_protocol"]:
        raise ValueError("Independent audit changes stationary source protocol")
    calibration_seeds={
        seed for s in calibration["sources"]
        for seed in (s["seed"],s["training_seed"])}
    audit_seeds={
        seed for s in sources
        for seed in (s["seed"],s["training_seed"])}
    if calibration_seeds & audit_seeds:
        raise ValueError("Passive detector audit reused calibration random streams")
    target=float(calibration["stationary_max_false_alarms_per_1000"])
    threshold=float(calibration["selected"]["threshold"])
    count=sum(len(_simulate(s["values"],calibration["detector"],threshold,
                           calibration["parameters"])) for s in sources)
    steps=sum(s["steps"] for s in sources)
    rate=1000*count/steps
    passed=rate<=target
    result={
        "schema":"drift-bgd-passive-audit-v1",
        "detector":calibration["detector"],
        "calibration_sha256":hashlib.sha256(raw).hexdigest(),
        "code_fingerprint":sources[0]["code_fingerprint"],
        "source_run_count":len(sources),"source_steps":steps,
        "false_alarms":count,"false_alarms_per_1000":rate,
        "max_false_alarms_per_1000":target,
        "independent_audit_passed":passed,
        "sources":[{k:v for k,v in s.items() if k!="values"}
                   for s in sources],
    }
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,
                           allow_nan=False)+"\n")
    if not passed:
        raise ValueError("Independent passive alarm audit failed stationary false-alarm budget")
    return result
