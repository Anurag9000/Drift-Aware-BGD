"""Switch frequency is a distinct RQ1 factor, not silently confused with rate."""
from dataclasses import replace

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.study_planner import plan_study


def _base():
    cfg=RunConfig()
    return replace(cfg,stream=replace(cfg.stream,total_steps=5000))


def test_complete_frequency_rate_methods_seeds_factorial():
    jobs=plan_study(_base(),study="switch_frequency",
        seeds=(901,902),methods=("none","selective"))
    # K={2,4,8,16} x R={0,50,200} x 2 seeds x 2 methods
    assert len(jobs)==48
    assert len({x.digest() for x in jobs})==len(jobs)
    assert {j.stream.switch_count for j in jobs}=={2,4,8,16}
    assert {j.stream.transition_steps for j in jobs}=={0,50,200}
    assert all(j.stream.total_steps==5000 for j in jobs)
    assert all(j.stream.num_domains==2 for j in jobs)
    assert all(j.stream.scenario=="rapid_switch" for j in jobs)
    assert {j.stream.training_seed for j in jobs}=={901,902}


@pytest.mark.parametrize("switches,rate",[
    (2,0),(4,50),(8,200),(16,0),(16,200),
])
def test_frequency_schedule_has_exact_switch_count_and_budget(switches,rate):
    cfg=replace(_base().stream,scenario="rapid_switch",num_domains=2,
                switch_count=switches,transition_steps=rate)
    cfg.validate()
    schedule=make_schedule(cfg)
    assert len(schedule)==5000
    assert len(schedule.transitions())==switches
    assert len([p for p in schedule.steps if p.phase=="transition"])==switches*rate
    assert len([p for p in schedule.steps if p.phase=="hold"])==5000-switches*rate
    assert sum(schedule.exposure_counts())==5000*cfg.batch_size
    assert {p.from_domain for p in schedule.steps}<={0,1}


def test_frequency_study_rejects_infeasible_fixed_horizon():
    cfg=_base()
    cfg=replace(cfg,stream=replace(cfg.stream,total_steps=1000))
    with pytest.raises(ValueError,match="infeasible"):
        plan_study(cfg,study="switch_frequency",seeds=(901,),
                   methods=("none",))
