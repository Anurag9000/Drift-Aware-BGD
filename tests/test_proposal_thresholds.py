"""Three-signal CUSUM independent validation FPR calibration."""
from dataclasses import replace
import pytest
from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.proposal_thresholds import (
    replay_stationary_alarm_rate, select_stationary_cusum_thresholds,
)


CAL = {key: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
       for key in ("surprise", "kl", "conflict")}


def config():
    return DetectorConfig(
        mode="proposal_cusum", enabled=True, calibration=CAL,
        cusum_weights=(1.0, 0.0, 0.0), cusum_kappa=0.1,
        cusum_low=1.0, cusum_high=3.0, warmup_steps=0
    )


def constant_trace(n=1000, val=0.0):
    return [{"step": i+1, "prequential_nll": val,
             "lagged_posterior_kl": 0.0,
             "lagged_gradient_conflict": 0.0} for i in range(n)]


def test_stationary_zero_signal_has_zero_false_alarms():
    score = replay_stationary_alarm_rate(constant_trace(), config())
    assert score["false_alarms_per_1000"] == 0
    assert score["alarms"] == 0


def test_threshold_selection_meets_stated_budget():
    rows = constant_trace()
    for idx in (100, 300, 500, 700, 900):
        rows[idx]["prequential_nll"] = 20.0
    result = select_stationary_cusum_thresholds(
        rows, CAL, config(), target_false_alarms_per_1000=1,
        kappas=(0.2, 0.5, 2.0), highs=(3.0, 10.0, 50.0))
    assert result["calibrated"]
    assert result["selected"]["false_alarms_per_1000"] <= 1
    assert result["candidate_count"] == 9


def test_threshold_selection_rejects_invalid_budget():
    with pytest.raises(ValueError):
        select_stationary_cusum_thresholds(
            constant_trace(), CAL, config(),
            target_false_alarms_per_1000=-1)


def test_replay_rejects_missing_step():
    rows = constant_trace(3)
    rows[1]["step"] = 4
    with pytest.raises(ValueError, match="Non-contiguous"):
        replay_stationary_alarm_rate(rows, config())


def test_source_detector_must_be_enabled_and_calibrated():
    with pytest.raises(ValueError):
        replay_stationary_alarm_rate(
            constant_trace(), replace(config(), enabled=False))



def test_zero_alarm_holdout_cannot_claim_population_one_per_thousand():
    from drift_aware_bgd.proposal_thresholds import one_sided_binomial_upper
    upper = one_sided_binomial_upper(0, 1000)*1000
    assert 2.9 < upper < 3.1
    assert 0.99 < one_sided_binomial_upper(0, 3000)*1000 < 1.01


def test_more_alarms_implies_higher_iid_upper_limit():
    from drift_aware_bgd.proposal_thresholds import one_sided_binomial_upper
    assert one_sided_binomial_upper(1, 1000) > one_sided_binomial_upper(0, 1000)
    with pytest.raises(ValueError):
        one_sided_binomial_upper(3, 2)


def test_multiple_stationary_runs_report_per_run_and_uncertainty():
    from drift_aware_bgd.proposal_thresholds import fit_disjoint_cusum_thresholds
    rows = [constant_trace(1000), constant_trace(1000), constant_trace(1000)]
    selected = fit_disjoint_cusum_thresholds(
        rows, CAL, config(), target_false_alarms_per_1000=1.0,
        kappas=(0.2, 0.5), highs=(3.0, 10.0))
    assert selected["stationary_holdout_run_count"] == 3
    assert selected["stationary_holdout_total_steps"] == 3000
    assert len(selected["selected"]["per_run"]) == 3
    assert 0.99 < selected["selected"]["iid_binomial_95pct_upper_per_1000"] < 1.01
    assert "Empirical" in selected["claim_scope"]



def test_stationary_occupancy_detects_single_alarm_that_never_clears():
    from drift_aware_bgd.proposal_thresholds import fit_disjoint_cusum_thresholds
    rows = constant_trace(1000, val=20.0)
    cfg = config()
    rate = replay_stationary_alarm_rate(rows, cfg)
    # One entering alarm can mask virtually permanent false activity.
    assert rate["alarms"] == 1
    assert rate["false_alarms_per_1000"] == 1.0
    assert rate["active_fraction"] > 0.95
    assert rate["longest_active_streak"] > 950
    with pytest.raises(ValueError, match="occupancy"):
        fit_disjoint_cusum_thresholds(
            [rows, rows, rows], CAL, cfg,
            target_false_alarms_per_1000=1,
            max_stationary_active_fraction=0.05,
            kappas=(0.2,), highs=(3.0,))


def test_stationary_occupancy_cap_is_predeclared_and_reported():
    from drift_aware_bgd.proposal_thresholds import fit_disjoint_cusum_thresholds
    selected = fit_disjoint_cusum_thresholds(
        [constant_trace(1000), constant_trace(1000), constant_trace(1000)],
        CAL, config(), target_false_alarms_per_1000=1,
        max_stationary_active_fraction=0.05,
        kappas=(0.2,), highs=(3.0,))
    assert selected["max_stationary_active_fraction"] == 0.05
    assert selected["selected"]["active_fraction"] == 0



def test_stationary_alarm_rate_uses_only_post_warmup_exposure():
    from dataclasses import replace
    rows = constant_trace(1000)
    rows[250]["prequential_nll"] = 20.0
    source = replay_stationary_alarm_rate(rows, replace(config(), warmup_steps=200))
    assert source["steps"] == 1000
    assert source["eligible_steps"] == 800
    assert source["excluded_warmup_steps"] == 200
    assert source["alarms"] == 1
    assert source["false_alarms_per_1000"] == 1.25
    assert source["active_fraction"] > 0.0


def test_replay_rejects_zero_post_warmup_exposure():
    from dataclasses import replace
    with pytest.raises(ValueError, match="post-warmup"):
        replay_stationary_alarm_rate(constant_trace(100),
                                     replace(config(),warmup_steps=100))
