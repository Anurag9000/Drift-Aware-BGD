"""Transient B->A recovery is distinct from damage and pre-existing competence."""
from copy import deepcopy
from dataclasses import replace

import pytest

from drift_aware_bgd.transient_recovery import transient_recovery_metrics
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.study_planner import plan_study
from drift_aware_bgd.schedule import make_schedule


EVENTS=[
    {"index":0,"start":10,"end":12,
     "from_domain":0,"to_domain":1},
    {"index":1,"start":25,"end":27,
     "from_domain":1,"to_domain":0},
]


def _snapshots():
    points=((0,.4),(10,.9),(12,.7),(20,.5),(25,.6),
            (27,.65),(30,.8),(35,.9),(40,.92))
    return [{"step":step,"accuracies":[acc,.3]}
            for step,acc in points]


def test_pulse_damage_pre_return_loss_and_confirmed_recovery():
    result=transient_recovery_metrics(_snapshots(),EVENTS)
    assert result["status"]=="ok"
    assert result["home_domain"]==0
    assert result["excursion_domain"]==1
    assert result["reference_step"]==10
    assert result["reference_accuracy"]==pytest.approx(.9)
    assert result["maximum_transient_damage"]==pytest.approx(.4)
    assert result["minimum_accuracy_step"]==20
    assert result["pre_return_damage"]==pytest.approx(.3)
    assert result["mean_time_weighted_transient_damage"]>0
    assert result["recovery_status"]=="attained"
    assert result["recovery_attainment_step"]==35
    assert result["recovery_confirmation_step"]==40
    assert result["recovery_delay_after_return_end"]==8
    assert not result["right_censored"]


def test_preexisting_competence_must_not_count_as_new_adaptation():
    rows=_snapshots()
    rows[4]["accuracies"][0]=.91
    result=transient_recovery_metrics(rows,EVENTS)
    assert result["maximum_transient_damage"]==pytest.approx(.4)
    assert result["already_at_reference_before_return"]
    assert result["recovery_status"]=="already_at_reference_before_return"
    assert result["recovery_attainment_step"] is None


def test_failure_to_recover_is_right_censored_not_false_zero_delay():
    rows=_snapshots()
    rows[7]["accuracies"][0]=.7
    rows[8]["accuracies"][0]=.8
    result=transient_recovery_metrics(rows,EVENTS)
    assert result["recovery_status"]=="right_censored"
    assert result["right_censored"]
    assert result["recovery_delay_after_return_end"] is None


def test_no_followup_is_not_observed_instead_of_censored():
    rows=[row for row in _snapshots() if row["step"]<=27]
    result=transient_recovery_metrics(rows,EVENTS)
    assert result["recovery_status"]=="not_observed"
    assert not result["right_censored"]


def test_non_pulse_or_impossible_event_order_is_rejected():
    rows=_snapshots()
    assert transient_recovery_metrics(rows,EVENTS[:1])["status"]=="not_applicable"
    wrong=deepcopy(EVENTS)
    wrong[1]["to_domain"]=2
    assert transient_recovery_metrics(rows,wrong)["status"]=="not_applicable"
    malformed=deepcopy(EVENTS)
    malformed[1]["start"]=10
    with pytest.raises(ValueError,match="boundaries"):
        transient_recovery_metrics(rows,malformed)


@pytest.mark.parametrize("tolerance,consecutive",[
    (-.1,2),(.02,0),(.02,True),(float("nan"),2),
])
def test_invalid_recovery_thresholds_and_persistence_are_rejected(
        tolerance,consecutive):
    with pytest.raises(ValueError):
        transient_recovery_metrics(_snapshots(),EVENTS,
                                   tolerance=tolerance,
                                   consecutive=consecutive)


def test_full_transient_recovery_factorial_and_fixed_horizon(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,name="synthetic",
                total_steps=1000),
                output_dir=str(tmp_path/"pulse_study"))
    jobs=plan_study(cfg,study="transient_recovery",
        seeds=(901,902),methods=("none","selective"))
    # pulse {10,50,200}, ramp {0,50,200}, severity {mild,strong}.
    assert len(jobs)==3*3*2*2*2
    assert len({j.digest() for j in jobs})==len(jobs)
    assert {j.stream.pulse_steps for j in jobs}=={10,50,200}
    assert {j.stream.transition_steps for j in jobs}=={0,50,200}
    assert all(j.stream.scenario=="pulse" for j in jobs)
    assert all(j.stream.num_domains==2 for j in jobs)
    assert all(j.stream.total_steps==1000 for j in jobs)
    for job in jobs:
        schedule=make_schedule(job.stream)
        transitions=schedule.transitions()
        assert len(transitions)==2
        assert [(e["from_domain"],e["to_domain"]) for e in transitions]==[
            (0,1),(1,0)]


def test_transient_recovery_grid_fails_on_insufficient_horizon():
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,total_steps=100,
                                   transition_steps=0))
    with pytest.raises(ValueError,match="exceeds fixed horizon"):
        plan_study(cfg,study="transient_recovery",
                   seeds=(901,),methods=("none",))
