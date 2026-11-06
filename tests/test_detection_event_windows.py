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
    assert result["matches"][1]["delay"]==1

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
