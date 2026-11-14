import pytest
from drift_aware_bgd.drift_rate_diagnostics import rate_response_diagnostics


def records(truth,signal):
    return ([{"rate_proxy":x} for x in signal],
            [{"true_drift_rate_proxy":x,"truth_measure":"latent_source_id_tv"}
             for x in truth])


def test_known_two_batch_delayed_signal_has_positive_lag_peak():
    truth=[0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.,0.]
    signal=[0.,0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.]
    pred,env=records(truth,signal)
    result=rate_response_diagnostics(pred,env,max_lag=3)
    assert result["status"]=="ok"
    assert result["highest_exploratory_correlation_lag"]==2
    assert result["highest_exploratory_correlation"]==pytest.approx(1.0)
    assert result["positive_truth_fraction"]==pytest.approx(2/12)


def test_perfect_change_ranking_works_for_rare_events():
    truth=[0.]*99+[1.]
    scores=[.1]*99+[.9]
    pred,env=records(truth,scores)
    result=rate_response_diagnostics(pred,env)
    assert result["average_precision"]==pytest.approx(1.)
    assert result["random_ranking_ap_baseline"]==pytest.approx(.01)


def test_fully_tied_scores_have_prevalence_average_precision():
    truth=[0.,1.,0.,0.,1.]
    pred,env=records(truth,[.5]*5)
    result=rate_response_diagnostics(pred,env)
    assert result["average_precision"]==pytest.approx(.4)
    assert result["highest_exploratory_correlation_lag"] is None


def test_stationary_truth_has_no_ap_or_spurious_correlation():
    pred,env=records([0.]*7,[.3,.4,.3,.2,.1,.3,.2])
    result=rate_response_diagnostics(pred,env)
    assert result["status"]=="stationary"
    assert result["average_precision"] is None
    assert result["positive_truth_fraction"]==0.


def test_missing_partial_population_truth_is_explicit():
    pred,env=records([0.,1.],[.1,.2])
    env[1].pop("true_drift_rate_proxy")
    assert rate_response_diagnostics(pred,env)["reason"]=="missing_exact_truth"


def test_nonfinite_prediction_and_mixed_measures_rejected():
    pred,env=records([0.,1.,0.],[.1,float("nan"),.1])
    with pytest.raises(ValueError,match="Nonfinite"):
        rate_response_diagnostics(pred,env)
    pred,env=records([0.,1.,0.],[.1,.2,.1])
    env[-1]["truth_measure"]="gaussian_joint_tv"
    assert rate_response_diagnostics(pred,env)["reason"]=="mixed_or_missing_truth_measure"


def test_negative_lag_signals_are_explicit_not_a_detection_claim():
    truth=[0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.]
    signal=[0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.,0.]
    pred,env=records(truth,signal)
    report=rate_response_diagnostics(pred,env,max_lag=2)
    assert report["highest_exploratory_correlation_lag"]==-1
