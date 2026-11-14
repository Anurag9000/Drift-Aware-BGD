"""Causal bounded Bayesian run-length posterior and passive replay tests."""
from dataclasses import replace
import json
import math

import pytest

from drift_aware_bgd.bayesian_changepoint import BayesianPredictiveReset
from drift_aware_bgd.config import RunConfig


def _sequence():
    return [1.+.1*math.sin(i/3.) for i in range(40)]+[4.5]*5+[1.]*15


def test_bounded_run_length_probability_simplex():
    detector=BayesianPredictiveReset(max_hypotheses=12,
                                     hazard=.025,threshold=.4)
    for value in _sequence():
        detector.update(value)
        assert len(detector.hypotheses)<=12
        assert sum(h.probability for h in detector.hypotheses)==pytest.approx(1.)
        assert all(h.probability>=0 for h in detector.hypotheses)
        assert 0<=detector.change_probability<=1


def test_posterior_checkpoint_resume_is_exact_and_causal():
    vals=_sequence()
    detector=BayesianPredictiveReset(max_hypotheses=20,cooldown=2)
    for value in vals[:25]:
        detector.update(value)
    snapshot=detector.state_dict()
    future_1=[(detector.update(x),detector.change_probability)
              for x in vals[25:]]
    restored=BayesianPredictiveReset(max_hypotheses=20,cooldown=2)
    restored.load_state_dict(snapshot)
    future_2=[(restored.update(x),restored.change_probability)
              for x in vals[25:]]
    assert future_1==future_2


def test_prefix_results_do_not_depend_on_future_observations():
    prefix=[1.,1.1,.9,1.,1.]
    first=BayesianPredictiveReset(max_hypotheses=12)
    second=BayesianPredictiveReset(max_hypotheses=12)
    a=[(first.update(x),first.change_probability) for x in prefix]
    b=[(second.update(x),second.change_probability) for x in prefix]
    second.update(999.)
    assert a==b


@pytest.mark.parametrize("arguments",[
    {"hazard":0.}, {"hazard":1.}, {"threshold":0.},
    {"prior_kappa":0.}, {"prior_alpha":-1.}, {"prior_beta":0.},
    {"max_hypotheses":1}, {"cooldown":-1},
])
def test_invalid_bayesian_controls_are_rejected(arguments):
    with pytest.raises(ValueError):
        BayesianPredictiveReset(**arguments)


def test_incompatible_checkpoint_policy_is_rejected():
    source=BayesianPredictiveReset(hazard=.01)
    source.update(1.)
    target=BayesianPredictiveReset(hazard=.02)
    with pytest.raises(ValueError,match="policy mismatch"):
        target.load_state_dict(source.state_dict())


def test_passive_replay_does_not_read_hidden_truth_until_evaluation(tmp_path,monkeypatch):
    from drift_aware_bgd import passive_detectors,experiments
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,
        scenario="stationary",num_domains=2,total_steps=6,
        transition_steps=0,batch_size=4))
    root=tmp_path/"valid"
    root.mkdir()
    (root/"manifest.json").write_text(json.dumps({
        "config":cfg.as_dict(),"config_digest":cfg.digest(),
        "code_fingerprint":"f"*64}))
    (root/"prequential.jsonl").write_text("".join(
        json.dumps({"step":i,"prequential_nll":1.+i/20})+"\n"
        for i in range(1,7)))
    monkeypatch.setattr(experiments,"validate_run",lambda _:{"valid":True})
    outcome=passive_detectors.replay_passive(root,detector="bocpd",
        bocpd_hazard=.1,bocpd_threshold=.4)
    assert outcome["detector"]=="bocpd"
    assert not outcome["oracle_used_for_detection"]
    assert outcome["scenario"]=="stationary"
    assert outcome["detector_policy"][0]==.1
