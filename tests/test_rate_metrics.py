from drift_aware_bgd.metrics import rate_tracking_metrics, stable_false_alarm_rate

def test_stationary_rate_is_not_invented():
    stream=[{"phase":"hold","transition_index":None,
             "source_domain_counts":[8,0],"mixture_weight":0.0,
             "is_continuous_trajectory":False} for _ in range(5)]
    prediction=[{"rate_proxy":0.0} for _ in range(5)]
    result=rate_tracking_metrics(prediction,stream,scenario="stationary")
    assert result["status"]=="stationary"
    assert result["rate_correlation"] is None

def test_false_alarm_denominator_is_stable_exposure():
    v=stable_false_alarm_rate([2,12,15],
       [{"start":10,"end":12}],20,tolerance=2)
    assert v["stable_steps"] < 20
    assert v["alarms_during_stable_steps"]==1
