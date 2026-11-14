"""Censoring-aware evaluator summary of adaptation time.

No task IDs or reference targets are passed into the learner. A successful
attainment is considered observed at the SECOND (or kth) consecutive
evaluator check that confirms it, never retroactively at the first check.
This prevents claiming an earlier causally confirmed recovery using future
evaluation evidence.

Kaplan-Meier curves are descriptive; they do not correct for dependence
between transitions in the same learned model or informative censoring.
"""
from __future__ import annotations

from collections import Counter
import math


VALID_STATUS={"attained","right_censored","already_at_target",
              "not_observed","missing_target"}


def adaptation_survival(adaptation: dict, *, tau: float | None = None) -> dict:
    if not isinstance(adaptation,dict):
        raise ValueError("Missing adaptation report")
    if adaptation.get("status")!="ok":
        return {"status":"unavailable",
                "reason":adaptation.get("reason","no_valid_adaptation_report")}
    events=adaptation.get("events")
    if not isinstance(events,list):
        raise ValueError("Adaptation events must be a list")
    counts=Counter()
    observations=[]
    for event in events:
        if not isinstance(event,dict):
            raise ValueError("Invalid adaptation event")
        status=event.get("status")
        if status not in VALID_STATUS:
            raise ValueError(f"Unknown adaptation event status: {status!r}")
        counts[status]+=1
        if status not in {"attained","right_censored"}:
            continue
        # The scientific event time is *confirmed* recovery, not the first
        # retrospectively successful evaluation (which needs future checks).
        field=("confirmation_delay" if status=="attained"
               else "measured_followup_updates")
        time=event.get(field)
        if (isinstance(time,bool) or not isinstance(time,(int,float))
                or not math.isfinite(time) or time<0):
            raise ValueError(f"Missing or invalid survival time: {field}")
        observations.append((float(time),status=="attained"))
    if tau is not None and (
            isinstance(tau,bool) or not isinstance(tau,(int,float)) or
            not math.isfinite(tau) or tau<0):
        raise ValueError("Restricted mean horizon tau must be finite and nonnegative")
    if not observations:
        return {"status":"no_at_risk_events","events_total":len(events),
                "counts":dict(sorted(counts.items())),
                "at_risk":0,"recovered":0,"censored":0,"curve":[],
                "median_confirmed_delay":None,"restricted_mean_delay":None,
                "restricted_horizon":tau}
    maximum=max(t for t,_ in observations)
    times=sorted({t for t,_ in observations})
    at_risk=len(observations)
    survival=1.0
    curve=[]
    for t in times:
        recovered=sum(1 for value,observed in observations if value==t and observed)
        censored=sum(1 for value,observed in observations if value==t and not observed)
        if recovered+censored>at_risk:
            raise AssertionError("Kaplan-Meier risk set cannot be negative")
        survival *= 1.0-recovered/at_risk
        curve.append({"time":t,"at_risk":at_risk,
                      "recovered":recovered,"censored":censored,
                      "survival_probability":survival})
        at_risk-=recovered+censored
    median=next((p["time"] for p in curve
                 if p["survival_probability"]<=.5),None)
    # When every still-at-risk episode has recovered, S(t) is identically
    # zero thereafter. A longer prespecified RMST horizon is then valid.
    # After residual censoring, positive survival beyond final follow-up
    # would be extrapolation and must remain forbidden.
    if tau is not None and tau>maximum and survival>0.0:
        raise ValueError(
            "Restricted mean horizon exceeds unresolved censored follow-up")
    rmst=None
    if tau is not None:
        # Time zero events are processed before positive-time exposure.
        current_time=0.0
        current_survival=1.0
        area=0.0
        for point in curve:
            event_time=point["time"]
            if event_time>tau:
                break
            area += (event_time-current_time)*current_survival
            current_time=event_time
            current_survival=point["survival_probability"]
        area += (tau-current_time)*current_survival
        rmst=area
    return {
        "status":"ok","events_total":len(events),
        "counts":dict(sorted(counts.items())),
        "at_risk":len(observations),
        "recovered":sum(observed for _,observed in observations),
        "censored":sum(not observed for _,observed in observations),
        "curve":curve,
        "median_confirmed_delay":median,
        "restricted_horizon":tau,
        "restricted_mean_delay":rmst,
        "time_unit":"completed_minibatch_updates",
        "limitations":("Success requires consecutive scheduled evaluator checks; "
                       "events within a run are dependent, and censoring may be informative. "
                       "An unobserved event is never treated as a failed recovery."),
    }
