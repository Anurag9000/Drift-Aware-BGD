"""Independent process-noise accounting from committed run evidence.

Scientific distinction:
  sum_t(mean_i Q[i,t]) is the cumulative process variance *per parameter*.
  optimizer.cumulative_diffusion is sum_{i,t} Q[i,t].
These must agree up to floating-point summation error.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from .config import RunConfig
from .experiments import validate_run


def _finite_scalar(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or (
            not math.isfinite(value)):
        raise ValueError(f"Invalid nonfinite {name}")
    return float(value)


def _pearson(a: list[float],b: list[float]) -> float | None:
    if len(a)!=len(b) or len(a)<3:
        return None
    ma,mb=statistics.fmean(a),statistics.fmean(b)
    va=sum((x-ma)**2 for x in a)
    vb=sum((y-mb)**2 for y in b)
    if va<=1e-30 or vb<=1e-30:
        return None
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(va*vb)


def variance_accounting(
    traces: list[dict],environment: list[dict], *,
    parameters: int, optimizer_cumulative_q: float | None,
    mode: str, relative_tolerance: float=1e-5
) -> dict:
    """Numerically check independent Q stream and optimizer counters."""
    if not traces or len(traces)!=len(environment):
        raise ValueError("Injection trace and evaluator stream must align")
    if isinstance(parameters,bool) or not isinstance(parameters,int) or parameters<1:
        raise ValueError("Invalid model parameter count")
    if relative_tolerance<0 or not math.isfinite(relative_tolerance):
        raise ValueError("Invalid cumulative-Q accounting tolerance")
    q=[]
    volatility=[]
    true_rate=[]
    caps=[]
    phases=defaultdict(list)
    for expected,(row,env) in enumerate(zip(traces,environment),start=1):
        if row.get("step")!=expected or env.get("step")!=expected:
            raise ValueError("Noncausal/nonaligned process-variance trace")
        added=_finite_scalar(row.get("added_variance_mean"),
                             "added_variance_mean")
        if added < -1e-12:
            raise ValueError("Negative injected process variance")
        added=max(0.,added)
        value=_finite_scalar(row.get("applied_volatility"),
                             "applied_volatility")
        rate=_finite_scalar(env.get("true_drift_rate_proxy"),"true drift rate")
        cap=_finite_scalar(row.get("cap_fraction",0.),"cap_fraction")
        if not 0<=cap<=1:
            raise ValueError("Invalid capped posterior fraction")
        if not 0<=value<=1:
            raise ValueError("Applied volatility outside [0,1]")
        if rate<0:
            raise ValueError("Evaluator true drift rate cannot be negative")
        phase=str(env.get("phase",""))
        if not phase:
            raise ValueError("Missing evaluator phase for process-noise analysis")
        q.append(added)
        caps.append(cap)
        volatility.append(value)
        true_rate.append(rate)
        phases[phase].append(added)
    cumulative_per_parameter=sum(q)
    cumulative_total=cumulative_per_parameter*parameters
    recorded=(_finite_scalar(optimizer_cumulative_q,"optimizer cumulative Q")
              if optimizer_cumulative_q is not None else None)
    # A relative tolerance is NOT an absolute tolerance. The previous
    # fallback max(1e-10,relative_tolerance) could silently accept an
    # arbitrary mismatch when cumulative Q is very small.
    discrepancy=(abs(recorded-cumulative_total)
                 if recorded is not None else None)
    magnitude=(max(abs(recorded),abs(cumulative_total))
               if recorded is not None else None)
    identity_pass=(recorded is not None and
        math.isclose(recorded,cumulative_total,
                     rel_tol=relative_tolerance,abs_tol=1e-15))
    if mode=="none" and any(x>1e-12 for x in q):
        raise ValueError("No-diffusion control injected nonzero Q")
    if recorded is not None and recorded < -1e-12:
        raise ValueError("Optimizer recorded negative cumulative diffusion")
    return {
        "schema":"drift-bgd-variance-accounting-v1",
        "parameter_count":parameters,
        "minibatches":len(q),
        "cumulative_injected_q_per_parameter":cumulative_per_parameter,
        "cumulative_injected_q_all_parameters":cumulative_total,
        "optimizer_recorded_cumulative_q":recorded,
        "relative_accounting_discrepancy":
            (discrepancy/max(1e-30,magnitude)
             if recorded is not None else None),
        "cumulative_accounting_passed":identity_pass,
        "mean_injected_q_per_batch":statistics.fmean(q),
        "positive_injection_batch_fraction":sum(x>0 for x in q)/len(q),
        "mean_cap_fraction":statistics.fmean(caps),
        "peak_injection":max(q),
        "correlation_injected_q_applied_volatility":_pearson(q,volatility),
        "correlation_injected_q_evaluator_truth_rate":_pearson(q,true_rate),
        "evaluator_truth_rate_units":sorted({
            str(row.get("truth_measure","unknown")) for row in environment}),
        "phase_q":{
            name:{"batches":len(values),
                  "cumulative_mean_q":sum(values),
                  "mean_q":statistics.fmean(values),
                  "positive_fraction":sum(x>0 for x in values)/len(values)}
            for name,values in sorted(phases.items())},
        "evaluation_leakage_note":(
            "Truth rate and phase are used only after run completion in this audit"),
    }


def audit_completed_run_variance(
    run_dir: str | Path, *, output: str | Path | None = None,
    relative_tolerance: float=1e-5
) -> dict:
    root=Path(run_dir)
    verified=validate_run(root)
    if not verified.get("valid"):
        raise ValueError("Process-variance audit requires independently valid run")
    manifest=json.loads((root/"manifest.json").read_text())
    summary=json.loads((root/"summary.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    if cfg.bgd.optimizer!="bgd":
        raise ValueError("Exact optimizer cumulative-Q accounting applies to BGD only")
    traces=[json.loads(x) for x in (root/"prequential.jsonl").read_text().splitlines()
            if x.strip()]
    env=[json.loads(x) for x in (root/"environment_truth.jsonl").read_text().splitlines()
         if x.strip()]
    result=variance_accounting(traces,env,parameters=int(summary["parameters"]),
        optimizer_cumulative_q=summary["posterior"]["cumulative_diffusion"],
        mode=cfg.diffusion.mode,relative_tolerance=relative_tolerance)
    result.update({"run":str(root),"config_digest":cfg.digest(),
                   "source_code_matches_current":verified.get(
                       "source_code_matches_current")})
    if output is not None:
        destination=Path(output)
        destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open("x") as f:
            f.write(json.dumps(result,sort_keys=True,indent=2,
                               allow_nan=False)+"\n")
    if not result["cumulative_accounting_passed"]:
        raise ValueError("Per-batch process-Q trace disagrees with optimizer accumulator")
    return result
