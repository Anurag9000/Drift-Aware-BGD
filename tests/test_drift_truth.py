import math
import pytest
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.drift_truth import DriftTruth

def test_abrupt_source_distribution_change_is_unit_rate():
    cfg=StreamConfig(num_domains=2,total_steps=20,batch_size=8,transition_steps=0)
    schedule=make_schedule(cfg)
    target=DriftTruth(cfg,schedule)
    change=schedule.transitions()[0]["start"]
    assert target.at(0).rate == 0
    assert target.at(change).rate == 1
    assert target.at(change+1).rate == 0

def test_linear_ramp_changes_causally_and_has_correct_exposure():
    cfg=StreamConfig(num_domains=2,total_steps=20,batch_size=8,transition_steps=4)
    schedule=make_schedule(cfg)
    target=DriftTruth(cfg,schedule)
    rates=[target.at(i).rate for i in range(len(schedule))]
    assert sum(rates) == pytest.approx(1.0)
    assert all(0 <= x <= 1 for x in rates)
    assert all(target.at(i).domain_probabilities is not None for i in range(20))

def test_continuous_rotation_rate_is_not_source_mixture_tv():
    cfg=StreamConfig(name="continuous_rotation",scenario="trajectory",
                     num_domains=2,total_steps=20,batch_size=8,transition_steps=4)
    target=DriftTruth(cfg,make_schedule(cfg))
    records=[target.at(i) for i in range(cfg.total_steps)]
    assert all(x.domain_probabilities is None for x in records)
    assert all(x.measure=="normalized_rotation_degrees_per_batch" for x in records)
    assert sum(x.rate for x in records) == pytest.approx(1.0)

def test_original_paper_probability_profile_is_supported():
    cfg=StreamConfig(scenario="paper_profile",num_domains=3,total_steps=60,batch_size=8)
    target=DriftTruth(cfg,make_schedule(cfg))
    for i in range(cfg.total_steps):
        item=target.at(i)
        assert sum(item.domain_probabilities)==pytest.approx(1.0)
        assert item.rate>=0

def test_hidden_rate_not_part_of_learner_batch():
    from drift_aware_bgd.data import LearnerBatch
    assert set(LearnerBatch.__dataclass_fields__)=={"inputs","labels"}


def test_continuous_rotation_trajectory_uses_angular_change_rate():
    cfg=StreamConfig(name="continuous_rotation",scenario="trajectory",
                     num_domains=3,total_steps=30,batch_size=8,
                     transition_steps=4,rotation_angles=(0.,20.,70.))
    target=DriftTruth(cfg,make_schedule(cfg))
    rows=[target.at(i) for i in range(cfg.total_steps)]
    assert all(x.measure=="normalized_rotation_degrees_per_batch" for x in rows)
    assert all(x.domain_probabilities is None for x in rows)
    assert sum(x.rate for x in rows)==pytest.approx(1.0)


def test_trajectory_refuses_noncontinuous_dataset():
    with pytest.raises(ValueError,match="continuous-rotation data"):
        StreamConfig(name="permuted",scenario="trajectory").validate()
