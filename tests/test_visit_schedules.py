from dataclasses import replace
import pytest
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.evaluation_schedule import required_evaluation_steps


def test_fixed_hold_rate_changes_total_exposure():
    cfg = StreamConfig(scenario="fixed_hold", num_domains=3,
                       batch_size=10, fixed_hold_steps=4,
                       total_steps=12, transition_steps=0)
    abrupt = make_schedule(cfg)
    gradual = make_schedule(replace(cfg, total_steps=16, transition_steps=2))
    assert len(abrupt) == 12 and abrupt.exposure_counts() == [40]*3
    assert len(gradual) == 16 and gradual.exposure_counts() == [50, 60, 50]
    assert len(gradual.transitions()) == 2


def test_custom_visits_recur_and_first_reference_is_initial_visit():
    cfg = StreamConfig(scenario="custom_visits", num_domains=3,
                       batch_size=8, total_steps=14, transition_steps=2,
                       visit_domains=(0,1,0), visit_holds=(3,4,3))
    schedule = make_schedule(cfg)
    assert len(schedule) == 14
    assert sum(schedule.exposure_counts()) == 112
    assert [(e["from_domain"],e["to_domain"])
            for e in schedule.transitions()] == [(0,1),(1,0)]
    refs, checkpoints = required_evaluation_steps(
        schedule, num_domains=3, interval=4)
    assert refs == [3,9,None]
    assert 0 in checkpoints and 14 in checkpoints


def test_hidden_domain_does_not_appear_in_learner_batch():
    from drift_aware_bgd.data import TaskFreeStream, make_synthetic
    cfg = StreamConfig(name="synthetic",scenario="custom_visits",
                       num_domains=3,batch_size=6,total_steps=8,
                       transition_steps=0,visit_domains=(0,2,0),
                       visit_holds=(2,3,3))
    train,_,_ = make_synthetic(cfg)
    stream=TaskFreeStream(cfg,*train)
    sources=[]
    for _ in range(8):
        env=stream.next_batch()
        assert set(vars(env.learner)) == {"inputs","labels"}
        sources.append(set(env.truth.source_domains.tolist()))
    assert sources == [{0}]*2+[{2}]*3+[{0}]*3


@pytest.mark.parametrize("field,value", [
    ("fixed_hold_steps",0),("total_steps",13),("transition_steps",3)])
def test_invalid_fixed_hold_is_rejected(field,value):
    cfg=StreamConfig(scenario="fixed_hold",num_domains=3,
                     batch_size=8,fixed_hold_steps=4,
                     total_steps=16,transition_steps=2)
    with pytest.raises(ValueError):
        replace(cfg, **{field:value}).validate()


@pytest.mark.parametrize("domains,holds", [
    ((0,1),(4,)),((0,0),(4,4)),((0,3),(4,4)),((0,1),(0,8))])
def test_invalid_custom_visits_are_rejected(domains,holds):
    cfg=StreamConfig(scenario="custom_visits",num_domains=3,
                     batch_size=8,total_steps=10,transition_steps=2,
                     visit_domains=domains,visit_holds=holds)
    with pytest.raises(ValueError):
        cfg.validate()
