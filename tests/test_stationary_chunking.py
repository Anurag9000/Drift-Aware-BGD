from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.data import make_synthetic, TaskFreeStream
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.drift_truth import DriftTruth
from drift_aware_bgd.metrics import stable_false_alarm_rate

def test_stationary_chunking_is_not_distribution_drift():
    cfg=StreamConfig(name="synthetic",scenario="stationary_chunks",
                     num_domains=2,total_steps=24,chunk_steps=4,
                     transition_steps=0,batch_size=8)
    schedule=make_schedule(cfg)
    truth=DriftTruth(cfg,schedule)
    assert not schedule.transitions()
    assert all(truth.at(i).rate==0 for i in range(cfg.total_steps))
    train,_,_=make_synthetic(cfg)
    stream=TaskFreeStream(cfg,*train)
    chunks=[]
    for _ in range(cfg.total_steps):
        env=stream.next_batch()
        chunks.append(env.truth.chunk_index)
        assert env.truth.source_domains.eq(0).all()
        assert len(env.learner.inputs)==cfg.batch_size
    assert chunks == [i//cfg.chunk_steps for i in range(cfg.total_steps)]

def test_chunk_boundaries_do_not_count_as_true_shifts():
    metrics=stable_false_alarm_rate([5,9,13],[],24)
    assert metrics["stable_steps"]==24
    assert metrics["alarms_during_stable_steps"]==3

def test_chunked_stream_exact_resume():
    cfg=StreamConfig(name="synthetic",scenario="stationary_chunks",
                     num_domains=2,total_steps=24,chunk_steps=4,
                     transition_steps=0,batch_size=8)
    train,_,_=make_synthetic(cfg)
    a=TaskFreeStream(cfg,*train)
    for _ in range(7):
        a.next_batch()
    state=a.state_dict()
    expected=[a.next_batch() for _ in range(17)]
    b=TaskFreeStream(cfg,*train)
    b.load_state_dict(state)
    for ref in expected:
        nxt=b.next_batch()
        assert nxt.learner.inputs.equal(ref.learner.inputs)
        assert nxt.learner.labels.equal(ref.learner.labels)
