"""Full-factorial, seed-linked hierarchical rate/severity inference tests."""
import math
import pytest

from drift_aware_bgd.hierarchical_rate import hierarchical_rq1, _cells


def _synthetic_factorial(*,split="test"):
    result=[]
    for seed in (41,42,43,44,45):
        offset={41:-.24,42:.13,43:-.11,44:.27,45:-.05}[seed]
        for rate in (0,50,200):
            for severity in ("mild","strong"):
                severity_shift=.04 if severity=="strong" else 0.
                for method in ("none","proposal_selective"):
                    treatment=method=="proposal_selective"
                    nll=(1.2+offset + .09*math.log1p(rate)
                         + severity_shift -
                         (.14+.035*math.log1p(rate))*(1 if treatment else 0)
                         + .005*math.sin(seed+rate))
                    result.append({
                        "method":method,"R":str(rate),
                        "severity":severity,"seed":str(seed),
                        "evaluation_split":split,
                        "rate_severity_protocol_sha256":"a"*64,
                        "training_seed":str(seed),
                        "transformation_seed":str(100000+seed),
                        "dataset_fingerprint_sha256":"b"*64,
                        "prequential_nll":nll,
                        "final_mean_accuracy":1.-nll/5.,
                    })
    return result


def _run(rows):
    return hierarchical_rq1(rows,
        methods=("none","proposal_selective"),
        metrics=("prequential_nll","final_mean_accuracy"),
        rates=(0,50,200),severities=("mild","strong"),
        seeds=(41,42,43,44,45))


def test_complete_factorial_is_stratified_and_seed_paired():
    rows=_synthetic_factorial()
    cells=_cells(rows,methods=("none","proposal_selective"),
        metrics=("prequential_nll",),rates=(0,50,200),
        severities=("mild","strong"),seeds=(41,42,43,44,45))
    assert len(cells)==1
    assert len(next(iter(cells.values())))==60


def test_missing_cell_is_an_explicit_failure():
    rows=_synthetic_factorial()
    rows.pop()
    with pytest.raises(ValueError,match="Incomplete"):
        _run(rows)


def test_reusing_dataset_seed_with_different_source_is_refused():
    rows=_synthetic_factorial()
    rows[0]["dataset_fingerprint_sha256"]="f"*64
    with pytest.raises(ValueError,match="unequal"):
        _run(rows)


def test_undeclared_shift_duration_and_duplicate_cell_rejected():
    rows=_synthetic_factorial()
    rows[0]["R"]="999"
    with pytest.raises(ValueError,match="unregistered"):
        _run(rows)
    rows=_synthetic_factorial()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError,match="Duplicate"):
        _run(rows)


def test_statistical_fit_is_honestly_labeled_with_full_factorial():
    pytest.importorskip("statsmodels")
    report=_run(_synthetic_factorial())
    assert report["model_count"]==2
    assert report["factorial_missing_cells"]==0
    assert report["random_effect"]=="seed random intercept"
    assert report["rate_transform"]=="log(1 + R_minibatches)"
    assert all(model["n_observations"]==60 for model in report["models"])
    assert all(model["status"] in {"converged","fit_failed"}
               for model in report["models"])
    for model in report["models"]:
        if model["status"]=="converged":
            assert model["predicted_method_effects"]
            assert any(term["term"].startswith("log_rate")
                       for term in model["coefficients"])
            assert all(not term["predeclared_hypothesis"] or
                       term["holm_adjusted_p"]>=term["wald_p_value"]
                       for term in model["coefficients"])
        else:
            assert model["error"]
            assert not model["predicted_method_effects"]


def test_validation_and_test_splits_cannot_be_pooled():
    report=_run(_synthetic_factorial(split="validation")+
                _synthetic_factorial(split="test"))
    assert report["model_count"]==4
    assert {m["evaluation_split"] for m in report["models"]}=={
        "validation","test"}
