"""Pareto comparisons use the intersection of complete seeds across methods."""
import pytest
from drift_aware_bgd.analysis import pareto_front


def row(method,seed,nll):
    return {
        "method":method,"seed":str(seed),"R":"200",
        "evaluation_split":"validation","code_fingerprint":"f"*64,
        "scenario":"balanced","severity":"strong",
        "prequential_nll":str(nll),
        "final_forgetting":str(nll/10),
        "retention_auc":str(1-nll/10),
    }


def test_pareto_uses_same_seed_set_for_every_compared_method():
    rows=[row("none",1,.1),row("none",2,9.0),
          row("selective",2,8.0)]
    out=pareto_front(rows)
    assert len(out)==1
    assert out[0]["method"]=="selective"
    assert out[0]["n_matched_seeds"]==1
    assert out[0]["matched_seeds"]==["2"]


def test_no_common_seed_means_no_comparable_pareto_frontier():
    assert pareto_front([row("none",1,.2),row("selective",2,.1)])==[]


def test_duplicate_seed_is_rejected():
    with pytest.raises(ValueError,match="Duplicate method/seed"):
        pareto_front([row("none",1,.1),row("none",1,.2)])


def test_nonfinite_outcomes_never_enter_frontier():
    rows=[row("none",1,float("nan")),row("selective",1,.4)]
    result=pareto_front(rows)
    assert len(result)==1 and result[0]["method"]=="selective"
