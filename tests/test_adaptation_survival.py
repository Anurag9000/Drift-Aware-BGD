"""Causally confirmed recovery and honest unobserved/censored event accounting."""
import pytest

from drift_aware_bgd.adaptation_survival import adaptation_survival
from drift_aware_bgd.metrics import adaptation_delay_metrics


def _event(idx,start,end,destination):
    return {"index":idx,"start":start,"end":end,
            "from_domain":1-destination,"to_domain":destination}


def test_one_update_pulse_without_eval_is_unobserved_not_censored():
    rows=[
        {"step":0,"accuracies":[.8,.1]},
        {"step":10,"accuracies":[.7,.1]},
        {"step":20,"accuracies":[.7,.2]},
    ]
    events=[_event(0,10,10,1),_event(1,11,11,0)]
    report=adaptation_delay_metrics(rows,events,{0:.9,1:.7})
    assert report["events"][0]["status"]=="not_observed"
    assert report["events"][0]["observation_count"]==0
    assert report["events"][0]["measured_followup_updates"] is None
    assert report["not_observed_count"]==1
    summary=adaptation_survival(report)
    assert summary["counts"]["not_observed"]==1
    # The second transition *does* have a later evaluation and remains censored.
    assert summary["at_risk"]==1


def test_success_is_confirmed_only_at_second_evaluation():
    rows=[
        {"step":0,"accuracies":[.8,.1]},
        {"step":10,"accuracies":[.8,.1]},
        {"step":11,"accuracies":[.8,.8]},
        {"step":19,"accuracies":[.8,.8]},
    ]
    event=[_event(0,10,10,1)]
    report=adaptation_delay_metrics(rows,event,{1:.7})
    first=report["events"][0]
    assert first["status"]=="attained"
    assert first["adaptation_delay"]==0
    assert first["confirmation_delay"]==8
    summary=adaptation_survival(report)
    assert summary["curve"][0]["time"]==8
    assert summary["median_confirmed_delay"]==8


def test_censoring_at_last_actual_evaluation_not_next_shift():
    rows=[
        {"step":0,"accuracies":[.8,.1]},
        {"step":10,"accuracies":[.8,.1]},
        {"step":12,"accuracies":[.7,.3]},
        {"step":30,"accuracies":[.3,.8]},
    ]
    events=[_event(0,10,10,1),_event(1,20,20,0)]
    report=adaptation_delay_metrics(rows,events,{1:.7,0:.9})
    first=report["events"][0]
    assert first["status"]=="right_censored"
    assert first["window_end"]==20
    assert first["measured_followup_updates"]==1  # measured at step 12 after onset 11
    summary=adaptation_survival(report)
    assert summary["censored"]==2


def test_kaplan_meier_risk_sets_and_rmst():
    events=[
        {"status":"attained","confirmation_delay":1},
        {"status":"right_censored","measured_followup_updates":2},
        {"status":"attained","confirmation_delay":3},
        {"status":"already_at_target"},
        {"status":"not_observed"},
    ]
    summary=adaptation_survival({"status":"ok","events":events},tau=3)
    assert summary["at_risk"]==3
    assert summary["recovered"]==2
    assert summary["censored"]==1
    assert [x["at_risk"] for x in summary["curve"]]==[3,2,1]
    assert summary["median_confirmed_delay"]==3
    assert summary["restricted_mean_delay"]==pytest.approx(7/3)


def test_empty_risk_set_has_no_fabricated_survival_curve():
    a=adaptation_survival({"status":"ok","events":[
        {"status":"not_observed"},{"status":"already_at_target"}]})
    assert a["status"]=="no_at_risk_events"
    assert a["curve"]==[] and a["median_confirmed_delay"] is None


def test_rmst_does_not_extrapolate_past_observed_followup():
    a={"status":"ok","events":[
        {"status":"right_censored","measured_followup_updates":5}]}
    with pytest.raises(ValueError,match="exceeds"):
        adaptation_survival(a,tau=10)
