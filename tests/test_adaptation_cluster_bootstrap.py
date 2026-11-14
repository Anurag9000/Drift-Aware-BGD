"""Independent training seeds, not transitions, define bootstrap clusters."""
import pytest

from drift_aware_bgd.adaptation_cluster_bootstrap import (
    seed_clustered_adaptation_contrast,
)


def _method(events_at, *, censor_at=10):
    return {
        str(seed):[
            {"status":"attained","confirmation_delay":events_at[seed]},
            {"status":"right_censored","measured_followup_updates":censor_at},
            {"status":"already_at_target"},
            {"status":"not_observed"},
        ]
        for seed in sorted(events_at)
    }


def test_stronger_treatment_has_negative_rmst_contrast():
    methods={
        "none":_method({41:8,42:8}),
        "selective":_method({41:3,42:3}),
    }
    result=seed_clustered_adaptation_contrast(
        methods,control="none",treatment="selective",tau=6,
        bootstrap_samples=250,bootstrap_seed=17)
    assert result["matched_seed_count"]==2
    rmst=result["contrasts"]["restricted_mean_unconfirmed_updates"]
    assert rmst["treatment_minus_control"] < 0
    assert rmst["cluster_percentile_95_high"] < 0
    assert result["contrasts"]["not_observed_fraction"]["treatment_minus_control"]==0


def test_frozen_seed_resampling_is_reproducible_and_preserves_pairs():
    methods={
        "none":_method({41:8,42:3}),
        "selective":_method({41:3,42:8}),
    }
    kwargs=dict(control="none",treatment="selective",tau=6,
                bootstrap_samples=250,bootstrap_seed=29)
    a=seed_clustered_adaptation_contrast(methods,**kwargs)
    b=seed_clustered_adaptation_contrast(methods,**kwargs)
    assert a==b
    outcome=a["contrasts"]["restricted_mean_unconfirmed_updates"]
    assert outcome["treatment_minus_control"]==pytest.approx(0)
    assert outcome["cluster_percentile_95_low"]<0
    assert outcome["cluster_percentile_95_high"]>0


def test_mismatched_seed_sets_cannot_claim_cluster_inference():
    methods={
        "none":_method({41:8,42:8}),
        "selective":_method({41:3}),
    }
    with pytest.raises(ValueError,match="identical completed seeds"):
        seed_clustered_adaptation_contrast(
            methods,control="none",treatment="selective",tau=6,
            bootstrap_samples=250)


def test_every_seed_needs_observed_event_and_adequate_horizon():
    methods={
        "none":_method({41:8,42:8}),
        "selective":_method({41:3,42:3}),
    }
    with pytest.raises(ValueError,match="Prespecified tau"):
        seed_clustered_adaptation_contrast(
            methods,control="none",treatment="selective",tau=11,
            bootstrap_samples=250)
    methods["none"]["42"]=[
        {"status":"not_observed"},
        {"status":"already_at_target"},
    ]
    with pytest.raises(ValueError,match="No measured recovery"):
        seed_clustered_adaptation_contrast(
            methods,control="none",treatment="selective",tau=6,
            bootstrap_samples=250)


def test_invalid_bootstrap_parameters_fail_closed():
    methods={"none":_method({41:8,42:8}),
             "selective":_method({41:3,42:3})}
    for invalid in (0,99,False,100001):
        with pytest.raises(ValueError,match="Bootstrap"):
            seed_clustered_adaptation_contrast(
                methods,control="none",treatment="selective",tau=6,
                bootstrap_samples=invalid)
    for invalid in (0,-1,float("nan"),float("inf")):
        with pytest.raises(ValueError,match="tau"):
            seed_clustered_adaptation_contrast(
                methods,control="none",treatment="selective",tau=invalid,
                bootstrap_samples=250)
