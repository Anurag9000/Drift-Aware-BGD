"""Causal, post-hoc detector operating-point audit (not model fitting).

A fixed completed prequential trace contains detector signals computed at
the time of each observation. This read-only replay compares signal
thresholds against hidden evaluator transitions *after training*.

The output is a threshold-sensitivity curve, NOT a closed-loop adaptation
result or a license to select thresholds on confirmatory test runs.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

from .config import RunConfig
from .experiments import validate_run
from .schedule import make_schedule
from .metrics import detection_metrics, stable_false_alarm_rate


SCORES={
    "volatility":"volatility",
    "rate_proxy":"rate_proxy",
    "positive_surprise_z":"surprise_z",
    "applied_volatility":"applied_volatility",
    "lagged_posterior_kl":"lagged_posterior_kl",
}


def _sample_signal(record: dict, score: str, index: int) -> float:
    source=SCORES[score]
    value=record.get(source)
    if value is None:
        # Missing lagged posterior KL in the first observation is a
        # declared unavailable state, not fabricated zero evidence.
        if score=="lagged_posterior_kl" and index==0:
            return 0.
        raise ValueError(f"Missing causal detector signal: {score} at {index+1}")
    if isinstance(value,bool) or not isinstance(value,(int,float)) or (
            not math.isfinite(value)):
        raise ValueError(f"Nonfinite causal detector signal: {score} at {index+1}")
    numeric=float(value)
    if score in {"positive_surprise_z"}:
        return max(0.,numeric)
    if numeric < -1e-12:
        raise ValueError(f"Negative nonnegative detector signal: {score}")
    return max(0.,numeric)


def alarm_indices(
    values: list[float], *, threshold: float,
    warmup: int=0, cooldown: int=0
) -> list[int]:
    """Rising-edge threshold alarms, exact one-based prequential timestamps."""
    if (isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or
            not math.isfinite(threshold) or threshold<=0):
        raise ValueError("A detector threshold must be finite and strictly positive")
    for label,value in (("warmup",warmup),("cooldown",cooldown)):
        if isinstance(value,bool) or not isinstance(value,int) or value<0:
            raise ValueError(f"{label} must be a nonnegative integer")
    previous=False
    last=-10**12
    out=[]
    for i,value in enumerate(values,start=1):
        if not math.isfinite(value):
            raise ValueError("Nonfinite recorded detector score")
        active=(i>warmup and value>=threshold)
        if active and not previous and i-last>cooldown:
            out.append(i)
            last=i
        previous=active
    return out


def detector_operating_curve(
    rows: list[dict], transitions: list[dict], *,
    score: str,thresholds: tuple[float,...],
    onset_tolerances: tuple[int,...]=(0,25,100,200),
    warmup: int=0,cooldown: int=0,
) -> dict:
    if score not in SCORES:
        raise ValueError("Unregistered causal detector signal")
    if (not rows or not thresholds or len(set(thresholds))!=len(thresholds)
            or any(isinstance(t,bool) or not isinstance(t,(int,float)) or
                   not math.isfinite(t) or t<=0 for t in thresholds)):
        raise ValueError("Invalid detector threshold sweep")
    if (not onset_tolerances or
            len(set(onset_tolerances))!=len(onset_tolerances) or
            any(isinstance(t,bool) or not isinstance(t,int) or t<0
                for t in onset_tolerances)):
        raise ValueError("Invalid declared onset tolerance sweep")
    if [r.get("step") for r in rows]!=list(range(1,len(rows)+1)):
        raise ValueError("Prequential trace is not one-based chronological")
    signals=[_sample_signal(row,score,i) for i,row in enumerate(rows)]
    outcomes=[]
    for threshold in sorted(map(float,thresholds)):
        alarms=alarm_indices(signals,threshold=threshold,
                             warmup=warmup,cooldown=cooldown)
        for tolerance in sorted(onset_tolerances):
            match=detection_metrics(alarms,transitions,len(rows),
                                    tolerance=tolerance)
            stable=stable_false_alarm_rate(
                alarms,transitions,len(rows),tolerance=tolerance)
            outcomes.append({
                "threshold":threshold,
                "onset_tolerance_batches":tolerance,
                "alarm_steps":alarms,
                "alarm_count":len(alarms),
                "event_recall":match["recall"],
                "event_precision":match["precision"],
                "event_f1":match["f1"],
                "mean_detection_delay":match["mean_detection_delay"],
                "event_false_alarms_per_1000":
                    match["false_alarms_per_1000_batches"],
                "stable_false_alarms_per_1000":
                    stable["stable_false_alarms_per_1000"],
                "stable_batches":stable["stable_steps"],
            })
    return {
        "schema":"drift-bgd-detector-operating-curve-v1",
        "signal":score,
        "signal_definition":SCORES[score],
        "thresholds":list(sorted(map(float,thresholds))),
        "onset_tolerances_batches":list(sorted(onset_tolerances)),
        "warmup_batches":warmup,"cooldown_batches":cooldown,
        "sample_count":len(rows),"transition_count":len(transitions),
        "operating_points":outcomes,
        "interpretation":(
            "Read-only threshold sweep of causal recorded prequential values; "
            "not a detector retrained or calibrated on this run"),
        "threshold_selection_allowed":False,
    }


def audit_completed_detector_curve(
    run_dir: str,output: str, *,
    score: str,thresholds: tuple[float,...],
    onset_tolerances: tuple[int,...]=(0,25,100,200),
    warmup: int=0,cooldown: int=0,
) -> dict:
    root=Path(run_dir)
    audit=validate_run(root)
    if not audit.get("valid"):
        raise ValueError("Operating-curve analysis requires complete valid run")
    manifest=json.loads((root/"manifest.json").read_text())
    cfg=RunConfig.from_dict(manifest["config"])
    rows=[json.loads(line) for line in
          (root/"prequential.jsonl").read_text().splitlines() if line.strip()]
    result=detector_operating_curve(
        rows,make_schedule(cfg.stream).transitions(),
        score=score,thresholds=thresholds,
        onset_tolerances=onset_tolerances,
        warmup=warmup,cooldown=cooldown)
    result.update({
        "run":str(root),"config_digest":cfg.digest(),
        "code_fingerprint":manifest["code_fingerprint"],
        "evaluation_split":manifest["evaluation_split"],
        "source_code_matches_current":audit.get("source_code_matches_current"),
        "scientific_caveat":(
            "Confirmatory test-set curves are descriptive only and must "
            "never be used to select a new deployment/primary threshold"),
    })
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as handle:
        handle.write(json.dumps(result,sort_keys=True,indent=2,
                                allow_nan=False)+"\n")
    return result
