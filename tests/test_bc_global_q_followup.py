"""Numerical global-Q matching and H4 follow-up plan invariants."""
from __future__ import annotations
from pathlib import Path
import runpy
import sys
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"


def get(file):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0,str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS/file),run_name="__bc_import__")


def test_global_Q_solver_matches_frozen_open_loop_integral():
    fit=get("fit_global_q.py")["solve_global_strength"]
    volatility=[0.0,0.1,0.5,1.0,0.25,0.0]
    base=0.06**2
    cap=0.5
    known=0.003
    target=sum(base*min(cap,known*x) for x in volatility)
    found,reconstructed=fit(volatility,target,base,cap)
    assert found==pytest.approx(known,rel=1e-5)
    assert reconstructed==pytest.approx(target,rel=1e-7)


@pytest.mark.parametrize("bad",[[],[float("nan")],[-.1],[1.1]])
def test_global_Q_solver_rejects_invalid_volatility(bad):
    fit=get("fit_global_q.py")["solve_global_strength"]
    with pytest.raises(ValueError):
        fit(bad,.1,1.,.5)


def test_postcore_followup_has_ten_distinct_validly_named_conditions():
    jobs=get("bc_followup.py")["catalog"]()
    assert len(jobs)==len({j["name"] for j in jobs})==10
    assert sum(j["scenario"]=="pulse" for j in jobs)==6
    assert sum(j["scenario"]=="custom_visits" for j in jobs)==2
    assert sum(j["scenario"]=="stationary_chunks" for j in jobs)==1
    assert sum(j["name"]=="h4_passive_R200" for j in jobs)==1
