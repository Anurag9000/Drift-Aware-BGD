"""Evaluator-only transient damage and recovery, with right censoring.

A temporary A->B->A source pulse creates three distinct phenomena:
(1) home-domain damage during excursion, (2) home competence BEFORE
return, and (3) restoration AFTER return. They must not be conflated.
All quantities are derived from scheduled held-out evaluations AFTER
online model updates, not fed into learner state or detector.
"""
from __future__ import annotations

import math


def _observations(rows:list[dict],domain:int):
    if not rows:
        raise ValueError("Pulse damage analysis requires held-out snapshots")
    steps=[row["step"] for row in rows]
    if (any(type(step) is not int or step<0 for step in steps) or
            steps!=sorted(set(steps))):
        raise ValueError("Pulse evaluator steps must be unique and increasing")
    for row in rows:
        accuracies=row.get("accuracies")
        if (not isinstance(accuracies,list) or domain>=len(accuracies)
                or isinstance(accuracies[domain],bool) or
                not isinstance(accuracies[domain],(int,float)) or
                not math.isfinite(accuracies[domain]) or
                not 0<=accuracies[domain]<=1):
            raise ValueError("Invalid pulse held-out domain accuracy")
    return [(row["step"],float(row["accuracies"][domain])) for row in rows]


def transient_recovery_metrics(
    rows:list[dict],transitions:list[dict], *,
    tolerance:float=.02,consecutive:int=2
) -> dict:
    """Evaluate one temporary two-transition pulse under frozen read-only truth.

    Onset is the first affected one-based training step; event starts/ends
    use the existing zero-based schedule convention.
    """
    if (isinstance(tolerance,bool) or
            not isinstance(tolerance,(int,float)) or
            not math.isfinite(tolerance) or not 0<=tolerance<=1 or
            type(consecutive) is not int or consecutive<1):
        raise ValueError("Invalid prespecified recovery threshold/persistence")
    if not rows:
        return {"status":"unavailable","reason":"missing_evaluator_snapshots"}
    events=sorted(transitions,key=lambda x:int(x["start"]))
    if len(events)!=2:
        return {"status":"not_applicable","reason":"requires_single_A_B_A_pulse"}
    outbound,inbound=events
    source=int(outbound["from_domain"])
    excursion=int(outbound["to_domain"])
    if (source==excursion or int(inbound["from_domain"])!=excursion
            or int(inbound["to_domain"])!=source):
        return {"status":"not_applicable","reason":"event_sequence_not_A_B_A"}
    start=int(outbound["start"])
    return_begin=int(inbound["start"])
    return_end=int(inbound["end"])
    last=int(rows[-1]["step"])
    if not 0<=start<=int(outbound["end"])<=return_begin<=return_end<=last:
        raise ValueError("Pulse transition boundaries are invalid")
    measures=_observations(rows,source)
    previous=[(t,a) for t,a in measures if t<=start]
    if not previous:
        return {"status":"unavailable","reason":"no_pre_pulse_reference"}
    baseline_step,baseline=previous[-1]
    # Damage is evaluated between the first shifted example and the
    # start of the return transition; no post-return benefit leaks in.
    during=[(t,a) for t,a in measures if start<t<=return_begin]
    before_return=[(t,a) for t,a in measures if t<=return_begin]
    if not during:
        return {"status":"unavailable","reason":"no_heldout_measurement_during_pulse"}
    latest_pre_return=before_return[-1]
    minimum_step,minimum_accuracy=min(during,key=lambda x:(x[1],x[0]))
    threshold=max(0.0,baseline-tolerance)
    already=latest_pre_return[1]>=threshold
    # Recovery can only be credited after the RETURN transition has
    # completed. Evaluation inside the return ramp is descriptive.
    follow=[(t,a) for t,a in measures if return_end<t<=last]
    attainment_step=None
    confirmation_step=None
    if not already:
        for i in range(0,len(follow)-consecutive+1):
            window=follow[i:i+consecutive]
            if all(acc>=threshold for _,acc in window):
                attainment_step=window[0][0]
                confirmation_step=window[-1][0]
                break
    if already:
        recovery_status="already_at_reference_before_return"
    elif not follow:
        recovery_status="not_observed"
    elif attainment_step is None:
        recovery_status="right_censored"
    else:
        recovery_status="attained"
    damage_curve=[(baseline_step,baseline)]+during
    deficit_auc=None
    if len(damage_curve)>=2:
        elapsed=damage_curve[-1][0]-damage_curve[0][0]
        if elapsed>0:
            area=sum((b[0]-a[0])*
                (max(0.,baseline-a[1])+max(0.,baseline-b[1]))/2
                for a,b in zip(damage_curve,damage_curve[1:]))
            deficit_auc=area/elapsed
    return {
        "schema":"drift-bgd-transient-recovery-v1",
        "status":"ok",
        "home_domain":source,"excursion_domain":excursion,
        "reference_step":baseline_step,"reference_accuracy":baseline,
        "outbound_onset_step":start+1,
        "return_onset_step":return_begin+1,
        "return_transition_end_step":return_end,
        "pulse_measurement_count":len(during),
        "minimum_accuracy_during_pulse":minimum_accuracy,
        "minimum_accuracy_step":minimum_step,
        "maximum_transient_damage":max(0.,baseline-minimum_accuracy),
        "mean_time_weighted_transient_damage":deficit_auc,
        "accuracy_immediately_before_return":latest_pre_return[1],
        "pre_return_damage":max(0.,baseline-latest_pre_return[1]),
        "already_at_reference_before_return":already,
        "recovery_reference_threshold":threshold,
        "consecutive_evaluations_required":consecutive,
        "recovery_status":recovery_status,
        "recovery_attainment_step":attainment_step,
        "recovery_confirmation_step":confirmation_step,
        "recovery_delay_after_return_end":(
            attainment_step-return_end if attainment_step is not None else None),
        "last_measured_step":follow[-1][0] if follow else None,
        "post_return_observation_count":len(follow),
        "final_accuracy":measures[-1][1],
        "final_accuracy_minus_pre_pulse_reference":measures[-1][1]-baseline,
        "right_censored":recovery_status=="right_censored",
        "notes":(
            "Damage/recovery are held-out home-domain metrics. "
            "No next-event or oracle signal enters online training."),
    }
