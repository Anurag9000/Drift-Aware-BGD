import pytest
from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.schedule import BalancedSchedule
from drift_aware_bgd.data import TaskFreeStream, make_synthetic


@pytest.mark.parametrize("R", [0, 50, 200, 800, 3200])
@pytest.mark.parametrize("ramp", ["linear", "cosine", "power"])
def test_exposure_balance(R, ramp):
    cfg = StreamConfig(transition_steps=R, ramp=ramp)
    schedule = BalancedSchedule(cfg)
    assert len(schedule) == 20000
    assert schedule.exposure_counts() == [512000] * 5
    assert all(step.batch_size == cfg.batch_size for step in schedule.steps)
    assert len(schedule.transitions()) == 4


def test_invalid_duration_rejected():
    with pytest.raises(ValueError):
        BalancedSchedule(StreamConfig(transition_steps=3201))


def test_stream_determinism_and_hidden_truth():
    cfg = StreamConfig(name="synthetic", num_domains=2, total_steps=10,
                       transition_steps=2, batch_size=8, validation_size=0)
    train, _, _ = make_synthetic(cfg)
    a = TaskFreeStream(cfg, *train)
    b = TaskFreeStream(cfg, *train)
    for _ in range(10):
        aa, bb = a.next_batch(), b.next_batch()
        assert set(vars(aa.learner)) == {"inputs", "labels"}
        assert aa.learner.inputs.equal(bb.learner.inputs)
        assert aa.learner.labels.equal(bb.learner.labels)
        assert aa.truth.source_domains.equal(bb.truth.source_domains)
    with pytest.raises(StopIteration):
        a.next_batch()


def test_stream_exact_resume():
    cfg = StreamConfig(name="synthetic", num_domains=2, total_steps=10,
                       transition_steps=2, batch_size=8, validation_size=0)
    train, _, _ = make_synthetic(cfg)
    a = TaskFreeStream(cfg, *train)
    for _ in range(4):
        a.next_batch()
    state = a.state_dict()
    expected = [a.next_batch() for _ in range(6)]
    b = TaskFreeStream(cfg, *train)
    b.load_state_dict(state)
    for sample in expected:
        next_sample = b.next_batch()
        assert next_sample.learner.inputs.equal(sample.learner.inputs)
        assert next_sample.learner.labels.equal(sample.learner.labels)
