"""Repeated home-return events must not borrow recovery from later excursions."""
from dataclasses import replace
from copy import deepcopy

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.study_planner import plan_study
from drift_aware_bgd.transient_recovery import multi_excursion_recovery_metrics


EVENTS=[
    {"index":0,"start":10,"end":12,"from_domain":0,"to_domain":1},
    {"index":1,"start":25,"end":27,"from_domain":1,"to_domain":0},
    {"index":2,"start":50,"end":52,"from_domain":0,"to_domain":2},
    {"index":3,"start":65,"end":67,"from_domain":2,"to_domain":0},
]


def _evaluations():
    points=(
        (0,.40),(10,.90),(15,.70),(20,.50),(25,.60),
        (27,.70),(30,.89),(40,.91),(50,.95),
        (55,.75),(60,.60),(65,.70),(67,.75),
        (70,.90),(80,.96),(90,.97),
    )
    return [{"step":step,"accuracies":[home,.30,.30]}
            for step,home in points]


def test_multiple_recovery_episodes_are_independently_measured():
    report=multi_excursion_recovery_metrics(_evaluations(),EVENTS)
    assert report["status"]=="ok"
    assert report["excursion_count"]==2
    assert report["evaluated_excursions"]==2
    assert report["home_domain"]==0
    assert report["attained_recovery_count"]==2
    assert report["right_censored_count"]==0
    first,second=report["episodes"]
    assert first["next_departure_step"]==50
    assert first["recovery_status"]=="attained"
    assert first["recovery_attainment_step"]==30
    assert first["recovery_confirmation_step"]==40
    assert second["recovery_status"]=="attained"
    assert second["minimum_accuracy_during_pulse"]==pytest.approx(.60)
    assert second["recovery_attainment_step"]==80
    assert second["recovery_confirmation_step"]==90
    assert second["reference_accuracy"]==pytest.approx(.95)
    assert report["mean_observed_recovery_delay"]==pytest.approx((3+13)/2)


def test_first_excursion_cannot_use_success_after_second_departure():
    rows=_evaluations()
    for row in rows:
        if row["step"] in (30,40,50):
            row["accuracies"][0]=.70
        if row["step"] in (80,90):
            row["accuracies"][0]=.99
    report=multi_excursion_recovery_metrics(rows,EVENTS)
    first=report["episodes"][0]
    assert first["recovery_status"]=="right_censored"
    assert first["recovery_attainment_step"] is None
    assert report["right_censored_count"]>=1


@pytest.mark.parametrize("events",[
    EVENTS[:2],
    EVENTS[:-1],
    [
        EVENTS[0],EVENTS[1],
        {**EVENTS[2],"from_domain":1},EVENTS[3],
    ],
])
def test_multi_pulse_requires_completed_common_home_excursions(events):
    report=multi_excursion_recovery_metrics(_evaluations(),events)
    assert report["status"]=="not_applicable"


def test_recovery_threshold_and_persistence_are_prespecified():
    with pytest.raises(ValueError,match="prespecified"):
        multi_excursion_recovery_metrics(_evaluations(),EVENTS,
                                         tolerance=-.01)


def test_complete_multi_pulse_study_has_alternating_return_events(tmp_path):
    base=RunConfig()
    base=replace(base,stream=replace(base.stream,
        total_steps=2000),output_dir=str(tmp_path))
    jobs=plan_study(base,study="multi_pulse_recovery",
        seeds=(901,902),methods=("none","selective"))
    assert len(jobs)==24*2*2
    assert len({cfg.digest() for cfg in jobs})==len(jobs)
    assert {cfg.stream.transition_steps for cfg in jobs}=={0,50,200}
    assert {cfg.stream.severity for cfg in jobs}=={"mild","strong"}
    assert {tuple(cfg.stream.visit_domains) for cfg in jobs}=={
        (0,1,0,1,0),(0,1,0,2,0)}
    assert all(cfg.stream.total_steps==2000 for cfg in jobs)
    assert all(cfg.stream.scenario=="custom_visits" for cfg in jobs)
    for cfg in jobs:
        schedule=make_schedule(cfg.stream)
        edges=schedule.transitions()
        assert len(schedule)==2000
        assert len(edges)==4
        assert [x["from_domain"] for x in edges]==[
            0,cfg.stream.visit_domains[1],0,cfg.stream.visit_domains[3]]
        assert [x["to_domain"] for x in edges]==[
            cfg.stream.visit_domains[1],0,cfg.stream.visit_domains[3],0]


def test_multi_pulse_study_fails_when_horizon_is_too_short():
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,total_steps=100,
                                   transition_steps=0))
    with pytest.raises(ValueError,match="Insufficient fixed horizon"):
        plan_study(cfg,study="multi_pulse_recovery",
                   seeds=(901,),methods=("none",))
