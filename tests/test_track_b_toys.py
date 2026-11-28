import numpy as np
import pytest
from drift_aware_bgd.track_b_toys import (
    exact_update,diag_vi_update,bgd_update,gaussian_kl,limits_examples,
    regression_trial,repeated_data,
)

def test_exact_and_diagonal_vi_agree_for_scalar():
    X=np.array([[1.],[2.]])
    m,P=exact_update(np.zeros(1),np.eye(1),X,np.array([1.,2.]),1.)
    q,v=diag_vi_update(np.zeros(1),np.ones(1),X,np.array([1.,2.]),1.)
    np.testing.assert_allclose(m,q)
    np.testing.assert_allclose(np.diag(P),v)
    assert gaussian_kl(q,v,m,P)==pytest.approx(0.)

def test_conditional_conflict_and_covariate_compatibility():
    rows={r["scenario"]:r for r in limits_examples()}
    assert rows["covariate"]["joint_tv"]>0
    assert rows["covariate"]["incompatibility"]==pytest.approx(0.)
    assert rows["conditional"]["incompatibility"]>0

def test_toy_reference_records_methods():
    r=regression_trial(1,2,.5,"abrupt",steps=10)
    assert len(r)==5
    assert r[0]["steps"]==10
    assert all(row["steps"]<=10 for row in r)

def test_repeated_identical_observations_not_fresh_evidence():
    rows=repeated_data()
    assert rows[0]["naive_independence_variance"]<rows[0]["unique_evidence_variance"]
    assert rows[-1]["naive_independence_variance"]==pytest.approx(rows[-1]["unique_evidence_variance"])
