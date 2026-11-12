"""Authors' exact 1-D toy VBS parity, causality and restart tests."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from drift_aware_bgd.vbs_gaussian import GaussianVBS


def original_toy():
    # Authors' toy module intentionally seeds global NumPy RNG on import.
    # Restore that global state to keep tests and study streams isolated.
    import scipy  # required only by the original reference import
    path=(Path(__file__).resolve().parents[1]/"upstream"/"vbs_original"/
          "toy_example"/"variational_beam_search.py")
    spec=importlib.util.spec_from_file_location("_vbs_original_toy",path)
    module=importlib.util.module_from_spec(spec)
    state=np.random.get_state()
    try:
        spec.loader.exec_module(module)
    finally:
        np.random.set_state(state)
    return module


@pytest.mark.parametrize("beam_size",[1,2,3,4])
def test_actual_authors_toy_results_match_our_beam(beam_size):
    xs=np.asarray([0.1,-0.3,1.2,1.5,1.1,-1.3,1.2])
    params={
        "broadening":2.0,"beam_size":beam_size,
        "noise_std":0.5,"prior_variance":10.0,"bias":0.2}
    upstream=original_toy().variational_beam_search(xs,**params)
    ours=GaussianVBS(**params)
    for x in xs:
        ours.observe(float(x))
    mu,var,score,decisions=upstream[:4]
    assert len(ours.hypotheses)==beam_size
    for idx,h in enumerate(ours.hypotheses):
        assert h.mean==pytest.approx(mu[idx,-1],abs=1e-10)
        assert h.variance==pytest.approx(var[idx,-1],abs=1e-10)
        assert h.log_score==pytest.approx(score[idx,-1],abs=1e-10)
        assert h.decisions==tuple(int(d) for d in decisions[idx])


def test_toy_gaussian_vbs_checkpoint_resume_is_exact():
    xs=[0.1,-0.3,1.2,1.5,1.1,-1.3,1.2]
    kwargs=dict(beam_size=3,noise_std=0.5,broadening=2.,
                prior_variance=10.,bias=0.2)
    full=GaussianVBS(**kwargs)
    for x in xs[:4]: full.observe(x)
    state=full.state_dict()
    resumed=GaussianVBS(**kwargs)
    resumed.load_state_dict(state)
    for x in xs[4:]:
        full.observe(x)
        resumed.observe(x)
    assert full.state_dict()==resumed.state_dict()


def test_vbs_prequential_predictive_and_change_probability_are_finite():
    import math
    learner=GaussianVBS(
        beam_size=3,noise_std=0.5,broadening=2.0)
    assert math.isfinite(learner.posterior_predictive_log_prob(0.7))
    with pytest.raises(RuntimeError,match="No VBS observation"):
        learner.change_probability()
    for x in [0.1,0.2,3.1,-2.0]:
        assert math.isfinite(learner.posterior_predictive_log_prob(x))
        learner.observe(x)
        assert 0<=learner.change_probability()<=1
        assert len(learner.hypotheses)<=3


def test_invalid_inputs_and_damaged_checkpoint_fail_closed():
    with pytest.raises(ValueError):
        GaussianVBS(beam_size=0,noise_std=0.5,broadening=1.0)
    with pytest.raises(ValueError):
        GaussianVBS(beam_size=2,noise_std=0.0,broadening=1.0)
    v=GaussianVBS(beam_size=2,noise_std=0.5,broadening=1.0)
    with pytest.raises(ValueError):
        v.observe(float("nan"))
    v.observe(0.0)
    old=v.state_dict()
    corrupt=v.state_dict()
    corrupt["hypotheses"][0]["variance"]=-1
    with pytest.raises(ValueError):
        v.load_state_dict(corrupt)
    assert v.state_dict()==old
    with pytest.raises(ValueError,match="beam_size mismatch"):
        GaussianVBS(beam_size=3,noise_std=0.5,
                    broadening=1.0).load_state_dict(old)
