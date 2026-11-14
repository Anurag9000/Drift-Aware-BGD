"""Scientific inference reports flag mathematical impossibility before GPU studies."""
import pytest

from drift_aware_bgd.paired_multitest import (
    paired_multitest_inference, exact_or_mc_signflip,
)


def _rows(seeds, rates=(200,), severities=("strong",)):
    rows=[]
    for severity in severities:
        for rate in rates:
            for seed in seeds:
                for method, outcome in (
                    ("none",1.0), ("proposal_selective",.8)):
                    rows.append({
                        "R":str(rate),"severity":severity,
                        "seed":str(seed),"method":method,
                        "evaluation_split":"test",
                        "training_seed":str(seed),
                        "transformation_seed":str(seed+10000),
                        "dataset_fingerprint_sha256":str(seed)*64,
                        "prequential_nll":str(outcome),
                        "final_mean_accuracy":str(1.0-outcome/3),
                    })
    return rows


def test_primary_300_job_design_has_30_unreachable_signflip_hypotheses():
    rows=_rows(range(41,46),
        rates=(0,50,200,800,3200),
        severities=("mild","medium","strong"))
    assert len(rows)==150  # Compare one treatment/control subset of 300 jobs.
    report=paired_multitest_inference(
        rows,metrics=("prequential_nll","final_mean_accuracy"),
        bootstrap_samples=100)
    assert report["hypothesis_family_size"]==30
    gate=report["signflip_resolution_audit"]
    assert not gate["any_contrast_first_holm_rejection_feasible"]
    assert gate["smallest_p_resolution"]==pytest.approx(.0625)
    assert gate["minimum_paired_seeds_for_first_holm_005"]==11
    assert all(not item["possible_nominal_p_under_005"]
               for item in report["comparisons"])


def test_increasing_to_eleven_seeds_clears_resolution_not_power_proof():
    report=paired_multitest_inference(
        _rows(range(41,52)),metrics=("prequential_nll","final_mean_accuracy"),
        bootstrap_samples=100)
    audit=report["signflip_resolution_audit"]
    assert audit["any_contrast_first_holm_rejection_feasible"]
    assert audit["smallest_p_resolution"]==pytest.approx(2/2048)
    assert all(item["paired_seed_count"]==11 for item in report["comparisons"])


def test_monte_carlo_cannot_fake_impossible_small_seed_significance():
    # Force stochastic MC mode even with only five paired observations.
    result=exact_or_mc_signflip(
        [1.0]*5,exact_max_n=1,iterations=100,seed=4)
    assert not result["exact"]
    assert result["p_value"]>=.0625
