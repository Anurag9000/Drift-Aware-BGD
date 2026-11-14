"""Independent post-run recomputation of evaluator-only research statistics.

All detector/metric definitions are recomputed from the original committed
prequential/evaluator/environment traces; stored summary estimates cannot
silently diverge while passing scientific validation.
"""
from __future__ import annotations

import math

from .metrics import (
    detection_metrics,recurrence_metrics,rate_tracking_metrics,
    gaussian_population_rate_tracking,stable_false_alarm_rate,
    evaluate_retention,
)
from .drift_rate_diagnostics import rate_response_diagnostics
from .transient_recovery import transient_recovery_metrics, multi_excursion_recovery_metrics


def _differences(expected,observed,path:str,problems:list[str]):
    if isinstance(expected,dict):
        if not isinstance(observed,dict):
            problems.append(f"{path}: missing/nonobject diagnostic result")
            return
        if set(expected)!=set(observed):
            problems.append(f"{path}: metric dictionary keys disagree")
            return
        for key,value in expected.items():
            _differences(value,observed[key],f"{path}.{key}",problems)
    elif isinstance(expected,list):
        if not isinstance(observed,list) or len(expected)!=len(observed):
            problems.append(f"{path}: metric array dimensions disagree")
            return
        for index,(a,b) in enumerate(zip(expected,observed)):
            _differences(a,b,f"{path}[{index}]",problems)
    elif expected is None:
        if observed is not None:
            problems.append(f"{path}: metric null state disagrees")
    elif isinstance(expected,bool):
        if type(observed) is not bool or expected!=observed:
            problems.append(f"{path}: metric flag mismatch")
    elif isinstance(expected,(int,float)):
        if (isinstance(observed,bool) or not isinstance(observed,(int,float))
                or not math.isfinite(expected)
                or not math.isfinite(observed) or
                not math.isclose(float(expected),float(observed),
                                 rel_tol=1e-8,abs_tol=1e-10)):
            problems.append(f"{path}: metric numerical mismatch")
    else:
        if type(observed) is not type(expected) or expected!=observed:
            problems.append(f"{path}: metric identity/label mismatch")


def audit_metric_consistency(
    *, summary: dict, prequential: list[dict],
    environment: list[dict],evaluations: list[dict],
    transitions: list[dict],hold_reference_steps:list[int | None],
    num_domains:int,scenario:str,dataset:str,
) -> dict:
    if (not prequential or not evaluations or
            len(prequential)!=len(environment)):
        raise ValueError("Trace-aligned completed run required for metric consistency")
    alarms=[row["step"] for row in prequential if row["alarm"]]
    total=len(prequential)
    expected={
        "detection":detection_metrics(alarms,transitions,total),
        "stable_false_alarms":stable_false_alarm_rate(
            alarms,transitions,total),
        "recurrence":recurrence_metrics(evaluations,transitions),
        "rate_tracking":rate_tracking_metrics(
            prequential,environment,scenario=scenario),
        "latent_rate_diagnostics":rate_response_diagnostics(
            prequential,environment),
        "retention":evaluate_retention(
            evaluations,hold_reference_steps,num_domains),
        "transient_recovery":(
            transient_recovery_metrics(evaluations,transitions)
            if scenario=="pulse"
            else {"status":"not_applicable","reason":"non_pulse_stream"}),
        "multi_excursion_recovery":(
            multi_excursion_recovery_metrics(evaluations,transitions)
            if scenario=="custom_visits"
            else {"status":"not_applicable","reason":"non_custom_visit_stream"}),
    }
    if dataset=="gaussian":
        expected["gaussian_population_rate_tracking"]=(
            gaussian_population_rate_tracking(
                prequential,environment,scenario=scenario))
        expected["gaussian_population_rate_diagnostics"]=(
            rate_response_diagnostics(prequential,environment,
                truth_key="gaussian_population_joint_tv_rate",
                measure_key="gaussian_population_truth_measure"))
    else:
        default={"status":"not_applicable","reason":"non_gaussian_data"}
        expected["gaussian_population_rate_tracking"]=default
        expected["gaussian_population_rate_diagnostics"]=default
    problems=[]
    if not isinstance(summary,dict):
        raise ValueError("Completed metric summary must be a dictionary")
    for key,computed in expected.items():
        _differences(computed,summary.get(key),key,problems)
    return {
        "schema":"drift-bgd-metric-consistency-v1",
        "valid":not problems,
        "problems":problems,
        "statistics_recomputed":sorted(expected),
        "metric_classes_recomputed":len(expected),
        "all_trace_steps":total,
        "heldout_evaluations":len(evaluations),
    }
