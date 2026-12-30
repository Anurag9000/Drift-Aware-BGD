"""Detector alarms must not be credited to older transitions after a new one starts."""
import pytest
from drift_aware_bgd.metrics import detection_metrics

def test_rapid_switching_disjoint_matching_windows():
    events=[{"index":0,"start":10,"end":15},
            {"index":1,"start":20,"end":25}]
    # An alarm after the second shift must NEVER count toward shift zero.
    result=detection_metrics([21],events,100,tolerance=100)
    assert result["matched"]==1
    assert result["matches"][0]["alarm_step"] is None
    assert result["matches"][1]["alarm_step"]==21
    assert result["matches"][1]["delay"]==0

def test_alarm_matching_is_one_to_one_and_false_alarms_are_preserved():
    events=[{"index":0,"start":10,"end":12},
            {"index":1,"start":20,"end":22}]
    result=detection_metrics([11,12,21,80],events,100,tolerance=5)
    assert result["matched"]==2
    assert result["false_alarms"]==2
    assert result["recall"]==1.0
    assert result["precision"]==.5

def test_duplicate_alarms_cannot_be_silently_deduplicated():
    with pytest.raises(ValueError,match="Duplicate"):
        detection_metrics([5,5],[],100)


def test_alarm_on_last_old_domain_batch_is_not_shift_detection():
    events=[{"index":0,"start":10,"end":10}]
    result=detection_metrics([10],events,100,tolerance=2)
    assert result["matched"]==0
    assert result["false_alarms"]==1

def test_alarm_on_first_new_domain_batch_has_zero_delay():
    events=[{"index":0,"start":10,"end":10}]
    result=detection_metrics([11],events,100,tolerance=2)
    assert result["matched"]==1
    assert result["matches"][0]["delay"]==0

def test_stationary_false_alarm_windows_exclude_only_post_onset_batches():
    from drift_aware_bgd.metrics import stable_false_alarm_rate
    events=[{"index":0,"start":10,"end":10}]
    result=stable_false_alarm_rate([10,11],events,20,tolerance=1)
    assert result["alarms_during_stable_steps"]==1


def test_matched_alarm_after_a_long_ramp_is_not_also_a_false_alarm():
    from drift_aware_bgd.metrics import stable_false_alarm_rate
    events=[{"index":0,"start":10,"end":50}]
    assert detection_metrics([53],events,100,tolerance=5)["matched"]==1
    assert stable_false_alarm_rate([53],events,100,tolerance=5)["alarms_during_stable_steps"]==0
