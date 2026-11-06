from drift_aware_bgd.detector_calibration import _replay_false_alarms
from drift_aware_bgd.config import DetectorConfig

def test_gradient_conflict_uses_only_previous_step():
    cfg=DetectorConfig(warmup_steps=2,use_gradient_conflict=True,
                       fast_decay=.4,persistent_decay=.7,
                       fast_low=.01,fast_high=.15,
                       persistent_low=.01,persistent_high=.15,
                       alarm_consecutive=1)
    data=[{"prequential_nll":1.0,"gradient_conflict":None},
          {"prequential_nll":1.0,"gradient_conflict":0.0},
          {"prequential_nll":1.0,"gradient_conflict":1.0},
          {"prequential_nll":1.0,"gradient_conflict":1.0},
          {"prequential_nll":1.0,"gradient_conflict":1.0}]
    assert _replay_false_alarms(data,cfg)[1] == 3
    # Mutating the last batch's POST-UPDATE gradient cannot affect the
    # current batch's drift alarm because it only enters on the next step.
    before=_replay_false_alarms(data,cfg)
    data[-1]["gradient_conflict"]=0.0
    after=_replay_false_alarms(data,cfg)
    assert before==after
