"""Stagewise post-run diagnostics; no training, no implicit hyperparameter tuning.

Checks immutable result integrity first, then identifies predictive, detector,
diffusion, posterior and compute anomalies. User-supplied acceptance targets
are reported, never used to silently modify the algorithm or run more jobs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from .config import RunConfig
from .experiments import validate_run
from .variance_audit import variance_accounting


POLICY_LIMITS={
    "min_final_seen_accuracy": (0.,1.),
    "max_mean_final_forgetting": (0.,1.),
    "max_prequential_nll": (0.,float("inf")),
    "max_false_alarms_per_1000": (0.,float("inf")),
    "max_final_mean_ece": (0.,1.),
    "min_latent_rate_ap": (0.,1.),
    "min_population_rate_ap": (0.,1.),
    "max_wall_seconds": (0.,float("inf")),
}
STAGES=("artifact","stream","prediction","detector","rate_tracking",
        "diffusion","posterior","evaluation","compute")


def _number(x, label):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
        raise ValueError(f"{label} must be a finite real number")
    return float(x)


def _targets(targets: dict | None) -> dict:
    if targets is None:
        return {}
    if not isinstance(targets,dict) or set(targets)-set(POLICY_LIMITS):
        raise ValueError("Unsupported scientific acceptance threshold key")
    checked={}
    for name,value in targets.items():
        v=_number(value,name)
        low,high=POLICY_LIMITS[name]
        if not low<=v<=high:
            raise ValueError(f"Out-of-range acceptance threshold {name}")
        checked[name]=v
    return checked


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def diagnose_run(path: str | Path, *, targets: dict | None = None) -> dict:
    root=Path(path)
    thresholds=_targets(targets)
    audit=validate_run(root)
    if not audit.get("valid"):
        return {
            "schema":"drift-bgd-stagewise-diagnostic-v1",
            "run":str(root),"artifact_valid":False,
            "stages":[{"name":"artifact","status":"failed",
                       "problems":audit.get("problems",[])}],
            "flags":[{"category":"artifact_invalid",
                      "message":"Do not analyze scientifically invalid run artifacts"}],
            "performance_thresholds":thresholds,
            "ready_for_scientific_aggregation":False,
        }
    summary=json.loads((root/"summary.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    traces=_read_jsonl(root/"prequential.jsonl")
    environments=_read_jsonl(root/"environment_truth.jsonl")
    evaluations=_read_jsonl(root/"evaluations.jsonl")
    if not traces or not environments or not evaluations:
        raise ValueError("Valid scientific artifact unexpectedly has missing traces")
    flags=[]
    stages=[]
    def flag(category, message, *, severity="warning"):
        flags.append({"category":category,"message":message,"severity":severity})
    stages.append({"name":"artifact","status":"passed",
                   "evidence":"validate_run independently passed"})
    actual_examples=sum(int(row["batch_size"]) for row in traces)
    planned_examples=cfg.stream.total_steps*cfg.stream.batch_size
    if actual_examples!=planned_examples:
        flag("exposure_mismatch","Observed batch count differs from frozen plan",
             severity="error")
    stages.append({"name":"stream",
                   "status":"passed" if actual_examples==planned_examples else "failed",
                   "examples":actual_examples,"expected_examples":planned_examples,
                   "truth_units":sorted({row["truth_measure"] for row in environments})})
    nll=[_number(row["prequential_nll"],"prequential_nll") for row in traces]
    accuracy=[_number(row["prequential_accuracy"],"prequential_accuracy")
              for row in traces]
    if any(not 0<=x<=1 for x in accuracy):
        flag("prediction_invalid","Prequential accuracy outside [0,1]",
             severity="error")
    mean_nll=statistics.fmean(nll)
    mean_acc=statistics.fmean(accuracy)
    midpoint=max(1,len(nll)//2)
    early=statistics.fmean(nll[:midpoint])
    late=statistics.fmean(nll[midpoint:])
    if late>early*1.5 and late>early+.2:
        flag("prequential_deterioration",
             "Second-half predictive NLL materially exceeds first-half NLL")
    stages.append({"name":"prediction","status":"passed",
                   "mean_prequential_nll":mean_nll,
                   "mean_prequential_accuracy":mean_acc,
                   "first_half_mean_nll":early,"second_half_mean_nll":late})
    alarms=sum(bool(row["alarm"]) for row in traces)
    false_rate=_number(summary["detection"]["false_alarms_per_1000_batches"],
                       "false alarms per 1000")
    if cfg.stream.scenario in {"stationary","stationary_chunks",
                                "stationary_noise"} and alarms:
        flag("stationary_false_alarms",
             f"{alarms} detector alarms in a no-change-over-time stream")
    if cfg.detector.mode=="off" and alarms:
        flag("no_detector_alarm","Null detector emitted an alarm",severity="error")
    stages.append({"name":"detector",
                   "status":"failed" if cfg.detector.mode=="off" and alarms else "passed",
                   "alarms":alarms,"false_alarms_per_1000":false_rate,
                   "detector_mode":cfg.detector.mode})
    latent=summary.get("latent_rate_diagnostics",{})
    population=summary.get("gaussian_population_rate_diagnostics",{})
    latent_ap=latent.get("average_precision")
    population_ap=population.get("average_precision")
    change_prevalence=latent.get("positive_truth_fraction")
    if latent.get("status")=="ok" and latent_ap is not None:
        random_ap=latent.get("random_ranking_ap_baseline")
        if (random_ap is not None and
                latent_ap <= random_ap+1e-8):
            flag("rate_ranking_not_above_prevalence",
                 "Rate proxy does not rank true changing minibatches above "
                 "the random-score precision baseline")
    lag=latent.get("highest_exploratory_correlation_lag")
    if isinstance(lag,int) and lag<0:
        flag("rate_signal_leads_truth",
             "Rate proxy is most correlated before hidden designed changes; "
             "check schedule predictability and timing, not causal foresight")
    if latent.get("status")=="unavailable":
        flag("rate_diagnostics_unavailable",
             "True-rate diagnostics unavailable for this recorded stream")
    stages.append({
        "name":"rate_tracking",
        "status":("passed" if latent.get("status") in {"ok","stationary"}
                  else "unavailable"),
        "truth_measure":latent.get("truth_measure"),
        "positive_rate_fraction":change_prevalence,
        "latent_rate_average_precision":latent_ap,
        "latent_random_average_precision":latent.get(
            "random_ranking_ap_baseline"),
        "latent_positive_only_correlation":latent.get("positive_only_correlation"),
        "exploratory_peak_signed_lag":lag,
        "gaussian_population_rate_average_precision":population_ap,
        "population_truth_status":population.get("status"),
    })
    q=[_number(row.get("added_variance_mean",0.),
               "injected process variance") for row in traces]
    max_q=max(q)
    mean_q=statistics.fmean(q)
    if any(x<-1e-12 for x in q):
        flag("negative_process_noise","Negative injected process variance",severity="error")
    if cfg.diffusion.mode=="none" and max_q>1e-12:
        flag("unauthorized_diffusion",
             "Diffusion-none baseline injected process variance",severity="error")
    variance_proof=None
    if cfg.bgd.optimizer=="bgd":
        try:
            variance_proof=variance_accounting(
                traces,environments,parameters=int(summary["parameters"]),
                optimizer_cumulative_q=summary["posterior"]["cumulative_diffusion"],
                mode=cfg.diffusion.mode)
            if not variance_proof["cumulative_accounting_passed"]:
                flag("injected_q_accounting_mismatch",
                     "Stored optimizer Q counter differs from independent trace sum",
                     severity="error")
        except (ValueError,KeyError,TypeError) as exc:
            flag("injected_q_accounting_mismatch",
                 "Could not verify posterior process-variance identity: "+str(exc),
                 severity="error")
    proposed=cfg.diffusion.mode.startswith("proposal_")
    if proposed:
        cap=cfg.bgd.std_init**2*min(
            cfg.diffusion.strength,cfg.diffusion.max_added_variance_ratio)
        if max_q>cap+max(1e-12,cap*1e-5):
            flag("injected_q_cap","Proposal process variance exceeded declared cap",
                 severity="error")
    stages.append({"name":"diffusion",
                   "status":"failed" if any(x["category"] in {
                        "unauthorized_diffusion","negative_process_noise",
                        "injected_q_cap","injected_q_accounting_mismatch"
                        } for x in flags) else "passed",
                   "mode":cfg.diffusion.mode,
                   "optimizer_q_accounting":
                       (None if variance_proof is None else {
                        "passed":variance_proof["cumulative_accounting_passed"],
                        "total_injected_q":variance_proof[
                            "cumulative_injected_q_all_parameters"]}),
                   "mean_added_variance":mean_q,
                   "max_added_variance":max_q,
                   "positive_injection_fraction":sum(x>0 for x in q)/len(q)})
    posterior=summary.get("posterior",{})
    if cfg.bgd.optimizer=="bgd":
        std_min=_number(posterior.get("std_min"),"posterior std_min")
        std_max=_number(posterior.get("std_max"),"posterior std_max")
        if std_min<=0 or std_max<std_min:
            flag("posterior_invalid","Posterior standard deviations invalid",
                 severity="error")
        if std_min < cfg.bgd.std_init*1e-3:
            flag("posterior_collapse",
                 "Some diagonal posterior stds contracted below 0.1% of initialization")
    stages.append({"name":"posterior",
                   "status":"failed" if any(x["category"]=="posterior_invalid"
                         for x in flags) else "passed",
                   "summary":posterior})
    retention=summary.get("retention",{})
    final_acc=retention.get("final_mean_accuracy_seen")
    final_ece=summary.get("final_mean_ece")
    stages.append({"name":"evaluation","status":"passed",
                   "evaluations":len(evaluations),
                   "final_seen_accuracy":final_acc,
                   "mean_final_forgetting":retention.get("mean_final_forgetting"),
                   "final_mean_ece":final_ece,
                   "final_mean_brier":summary.get("final_mean_brier")})
    wall=_number(summary.get("wall_seconds"),"wall seconds")
    if wall<=0:
        flag("compute_invalid","Nonpositive recorded wall time",severity="error")
    stages.append({"name":"compute",
                   "status":"failed" if wall<=0 else "passed",
                   "wall_seconds":wall,
                   "training_forwards":summary.get("training_forwards"),
                   "prediction_forwards":summary.get("prediction_forwards"),
                   "peak_cuda_allocated_bytes":summary.get("peak_cuda_allocated_bytes")})
    observed={
        "min_final_seen_accuracy":final_acc,
        "max_mean_final_forgetting":retention.get("mean_final_forgetting"),
        "max_prequential_nll":mean_nll,
        "max_false_alarms_per_1000":false_rate,
        "max_final_mean_ece":final_ece,
        "min_latent_rate_ap":latent_ap,
        "min_population_rate_ap":population_ap,
        "max_wall_seconds":wall,
    }
    comparisons=[]
    for name,limit in thresholds.items():
        val=observed[name]
        if val is None:
            passed=False
            reason="metric unavailable"
        else:
            val=_number(val,name)
            passed=(val>=limit if name.startswith("min_") else val<=limit)
            reason=None if passed else "outside prespecified acceptance threshold"
        comparisons.append({"metric":name,"observed":val,"threshold":limit,
                            "passed":passed,"reason":reason})
        if not passed:
            flag("acceptance_threshold_unmet",f"{name} did not satisfy its target")
    return {
        "schema":"drift-bgd-stagewise-diagnostic-v1",
        "run":str(root),
        "artifact_valid":True,
        "stages":stages,"flags":flags,
        "performance_thresholds":thresholds,
        "acceptance_comparisons":comparisons,
        "all_predeclared_targets_met":all(x["passed"] for x in comparisons),
        "ready_for_scientific_aggregation":not any(
            x["severity"]=="error" for x in flags),
        "important_caveat":(
            "Integrity readiness is not publication readiness; performance "
            "flags do not tune the model, select hyperparameters or establish "
            "causal inference"),
    }


def export_diagnostics(path: str, output: str, targets: dict | None=None) -> dict:
    report=diagnose_run(path,targets=targets)
    destination=Path(output)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x") as file:
        file.write(json.dumps(report,indent=2,sort_keys=True,
                              allow_nan=False)+"\n")
    return report
