"""Restricted means may extend past last observed *recovery*, not unresolved censoring."""
import pytest
from drift_aware_bgd.adaptation_survival import adaptation_survival
from drift_aware_bgd.adaptation_cluster_bootstrap import seed_clustered_adaptation_contrast


def test_full_recovery_identifies_long_horizon_rmst():
    events=[{"status":"attained","confirmation_delay":1},
            {"status":"attained","confirmation_delay":3}]
    summary=adaptation_survival({"status":"ok","events":events},tau=10)
    assert summary["restricted_mean_delay"]==pytest.approx(2.0)
    assert summary["curve"][-1]["survival_probability"]==0


def test_censored_survival_cannot_be_extended_past_followup():
    events=[{"status":"attained","confirmation_delay":1},
            {"status":"right_censored","measured_followup_updates":3}]
    with pytest.raises(ValueError,match="unresolved censored follow-up"):
        adaptation_survival({"status":"ok","events":events},tau=10)


def test_censoring_before_final_full_recovery_can_still_resolve_survival():
    events=[{"status":"right_censored","measured_followup_updates":1},
            {"status":"attained","confirmation_delay":3}]
    summary=adaptation_survival({"status":"ok","events":events},tau=7)
    assert summary["curve"][-1]["survival_probability"]==0
    assert summary["restricted_mean_delay"]==pytest.approx(3)


def test_cluster_bootstrap_accepts_resolved_short_trajectories():
    arms={
        "none":{str(seed):[{"status":"attained","confirmation_delay":3}]
                for seed in (41,42)},
        "selective":{str(seed):[{"status":"attained","confirmation_delay":1}]
                     for seed in (41,42)},
    }
    report=seed_clustered_adaptation_contrast(
        arms,control="none",treatment="selective",tau=10,
        bootstrap_samples=250,bootstrap_seed=17)
    contrast=report["contrasts"]["restricted_mean_unconfirmed_updates"]
    assert contrast["treatment_minus_control"]==pytest.approx(-2.0)
    assert contrast["cluster_percentile_95_low"]==pytest.approx(-2.0)
    assert contrast["cluster_percentile_95_high"]==pytest.approx(-2.0)
