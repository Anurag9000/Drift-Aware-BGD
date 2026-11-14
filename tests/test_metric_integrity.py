"""Recompute evaluator metrics rather than trusting recorded summary values."""
from copy import deepcopy

import pytest

from drift_aware_bgd.metric_integrity import audit_metric_consistency
from drift_aware_bgd.metrics import (
    detection_metrics,stable_false_alarm_rate,recurrence_metrics,
    evaluate_retention,rate_tracking_metrics,
)
from drift_aware_bgd.drift_rate_diagnostics import rate_response_diagnostics


def _case():
    rows=[{"step":step,"alarm":step==3,
           "rate_proxy":.01*step}
          for step in range(1,7)]
    environment=[{"step":step,
       "true_drift_rate_proxy":.1 if step in (3,4) else 0.,
       "truth_measure":"latent_source_id_total_variation_per_batch"}
       for step in range(1,7)]
    evaluation=[
        {"step":step,"accuracies":scores}
        for step,scores in ((0,[.3,.3]),(2,[.8,.2]),
                            (4,[.7,.7]),(6,[.6,.8]))]
    transitions=[{"index":0,"start":2,"end":4,
                  "from_domain":0,"to_domain":1}]
    summary={
        "detection":detection_metrics([3],transitions,6),
        "stable_false_alarms":stable_false_alarm_rate([3],transitions,6),
        "recurrence":recurrence_metrics(evaluation,transitions),
        "rate_tracking":rate_tracking_metrics(rows,environment,scenario="balanced"),
        "latent_rate_diagnostics":rate_response_diagnostics(rows,environment),
        "retention":evaluate_retention(evaluation,[2,4],2),
        "transient_recovery":{"status":"not_applicable",
                              "reason":"non_pulse_stream"},
        "multi_excursion_recovery":{"status":"not_applicable",
                                    "reason":"non_custom_visit_stream"},
        "gaussian_population_rate_tracking":{
            "status":"not_applicable","reason":"non_gaussian_data"},
        "gaussian_population_rate_diagnostics":{
            "status":"not_applicable","reason":"non_gaussian_data"},
    }
    return summary,rows,environment,evaluation,transitions


def _check(summary,rows,environment,evaluations,transitions):
    return audit_metric_consistency(
        summary=summary,prequential=rows,environment=environment,
        evaluations=evaluations,transitions=transitions,
        hold_reference_steps=[2,4],num_domains=2,
        scenario="balanced",dataset="synthetic")


def test_exactly_recomputed_evaluator_statistics_are_valid():
    result=_check(*_case())
    assert result["valid"] and not result["problems"]
    assert result["metric_classes_recomputed"]==10
    assert "detection" in result["statistics_recomputed"]


@pytest.mark.parametrize("category,key,corruption",[
    ("detection","false_alarms_per_1000_batches",400.),
    ("stable_false_alarms","alarms_during_stable_steps",1),
    ("retention","mean_final_forgetting",.99),
    ("rate_tracking","true_rate_proxy_mean",.99),
    ("latent_rate_diagnostics","average_precision",0.),
])
def test_corrupt_scientific_summary_is_flagged(category,key,corruption):
    data=list(_case())
    data[0]=deepcopy(data[0])
    data[0][category][key]=corruption
    report=_check(*data)
    assert not report["valid"]
    assert any(category in issue for issue in report["problems"])


def test_gaussian_metric_must_not_be_replaced_by_non_gaussian_placeholder():
    summary,rows,environment,evaluation,transitions=_case()
    summary["gaussian_population_rate_tracking"]["status"]="ok"
    report=_check(summary,rows,environment,evaluation,transitions)
    assert not report["valid"]
    assert any("gaussian_population" in issue for issue in report["problems"])


def test_missing_metrics_fail_closed():
    summary,rows,environment,evaluation,transitions=_case()
    summary.pop("recurrence")
    result=_check(summary,rows,environment,evaluation,transitions)
    assert not result["valid"]
    assert any("recurrence" in issue for issue in result["problems"])


def test_bool_cannot_masquerade_as_numeric_metric():
    summary,rows,environment,evaluation,transitions=_case()
    summary["detection"]["alarm_count"]=True
    result=_check(summary,rows,environment,evaluation,transitions)
    assert not result["valid"]


def test_evaluator_truth_is_not_a_learner_input():
    summary,rows,environment,evaluation,transitions=_case()
    for row in rows:
        assert "true_drift_rate_proxy" not in row
        assert "source_domain" not in row
    assert _check(summary,rows,environment,evaluation,transitions)["valid"]
