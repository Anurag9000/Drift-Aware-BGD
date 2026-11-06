"""Rate metrics consume evaluator-truth rate annotations, never learner metadata."""
from drift_aware_bgd.metrics import rate_tracking_metrics, stable_false_alarm_rate

def test_stationary_rate_is_not_invented():
    stream=[{"phase":"hold","transition_index":None,
             "source_domain_counts":[8,0],"mixture_weight":0.0,
             "is_continuous_trajectory":False,
             "true_drift_rate_proxy":0.0,
             "truth_measure":"latent_source_id_total_variation_per_batch"}
            for _ in range(5)]
    prediction=[{"rate_proxy":0.0} for _ in range(5)]
    result=rate_tracking_metrics(prediction,stream,scenario="stationary")
    assert result["status"]=="stationary"
    assert result["rate_correlation"] is None

def test_missing_truth_rate_fails_closed():
    prediction=[{"rate_proxy":0.0}]
    stream=[{"phase":"hold","source_domain_counts":[8,0]}]
    result=rate_tracking_metrics(prediction,stream,scenario="balanced")
    assert result["status"]=="unavailable"
    assert "not_recorded" in result["reason"]

def test_incompatible_truth_units_are_rejected():
    prediction=[{"rate_proxy":0.1},{"rate_proxy":0.2}]
    truth=[{"true_drift_rate_proxy":0.1,"truth_measure":"source_id_TV"},
           {"true_drift_rate_proxy":0.2,"truth_measure":"rotation_degrees"}]
    result=rate_tracking_metrics(prediction,truth,scenario="balanced")
    assert result["status"]=="unavailable"
    assert result["reason"]=="mixed_rate_measure_types"

def test_false_alarm_denominator_is_stable_exposure():
    result=stable_false_alarm_rate([2,12,15],
        [{"start":10,"end":12}],20,tolerance=2)
    assert result["stable_steps"] < 20
    # Alarm 12 falls within the change/grace interval; 2 and 15 do not.
    assert result["alarms_during_stable_steps"]==2
