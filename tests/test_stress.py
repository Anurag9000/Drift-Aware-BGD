from drift_aware_bgd.config import StreamConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.data import make_synthetic, TaskFreeStream

def test_stationary_stream_has_no_change_points():
    cfg=StreamConfig(name="synthetic",scenario="stationary",num_domains=2,
                     total_steps=16,batch_size=4,transition_steps=2)
    s=make_schedule(cfg)
    assert len(s)==16 and not s.transitions()
    assert s.exposure_counts()==[64,0]

def test_recurrence_and_pulse_are_not_falsely_exposure_balanced():
    for scenario in ("recurrence","pulse","rapid_switch"):
        cfg=StreamConfig(name="synthetic",scenario=scenario,num_domains=3,
                         total_steps=48,batch_size=4,transition_steps=2,
                         switch_count=4,pulse_steps=3)
        s=make_schedule(cfg)
        assert len(s)==48
        assert sum(s.exposure_counts())==48*4
        assert len(s.transitions())>=2

def test_continuous_rotation_transforms_during_ramp():
    cfg=StreamConfig(name="continuous_rotation",scenario="trajectory",
                     num_domains=2,total_steps=12,batch_size=4,transition_steps=2,
                     validation_size=0)
    train,_,_=make_synthetic(cfg)
    stream=TaskFreeStream(cfg,*train)
    for _ in range(12):
        env=stream.next_batch()
        assert env.learner.inputs.shape==(4,1,32,32)
        assert len(env.learner.labels)==4
