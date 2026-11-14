"""Observable and latent rate-tracking diagnostics retain distinct definitions."""
import pytest
from drift_aware_bgd.analysis import paired_effects


def row(method,diagnostic):
    return {
        "method":method, "seed":"41","R":"200",
        "comparison_protocol_sha256":"a"*64,
        "evaluation_split":"validation",
        "code_fingerprint":"b"*64,
        "dataset":"gaussian","scenario":"balanced",
        "ramp":"linear","severity":"strong",
        "batch_size":"8","mc_samples":"1","prediction_samples":"1",
        "num_domains":"2","model_hidden":"200",
        "training_seed":"41","transformation_seed":"100041",
        "gaussian_population_rate_correlation":str(diagnostic),
    }


def test_gaussian_population_diagnostic_is_pairable_but_not_latency_metric():
    results=paired_effects(
        [row("none",0.1),row("selective",0.8)],
        treatment="selective",control="none",
        metric="gaussian_population_rate_correlation",bootstrap_samples=100)
    assert len(results)==1
    assert results[0]["paired_mean_difference"]==pytest.approx(0.7)
