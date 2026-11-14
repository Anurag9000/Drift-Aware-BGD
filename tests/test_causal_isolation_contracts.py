"""Adversarial future-invariance and evaluator metadata isolation tests.

These tests deliberately do not use the environment's schedule or hidden
change-point labels to produce detector observations. The only detector
input is current pre-update prediction surprise; posterior and gradient
updates are supplied AFTER the observation and affect only future steps.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields,replace
from inspect import signature

import pytest
import torch

from drift_aware_bgd.config import DetectorConfig
from drift_aware_bgd.data import LearnerBatch,EnvironmentTruth,StreamEnvelope
from drift_aware_bgd.detector import VolatilityDetector
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM


def _config(proposal:bool):
    cfg=DetectorConfig()
    if proposal:
        calibration={
            name:{"median":0.,"mad":1.,"scale_floor":.1}
            for name in ("surprise","kl","conflict")
        }
        return replace(cfg,mode="proposal_cusum",enabled=True,
                       warmup_steps=2,calibration=calibration,
                       cusum_low=.1,cusum_high=20.,cusum_max=100.)
    return replace(cfg,mode="ema",enabled=True,warmup_steps=2)


def _detector(proposal:bool):
    cfg=_config(proposal)
    return ThreeSignalCUSUM(cfg) if proposal else VolatilityDetector(cfg)


def _gradient(value:float):
    return {"layer.weight":torch.tensor([[value,-value/2.]],dtype=torch.float64)}


def _observations(detector,values):
    out=[]
    for i,(surprise,kl,gradient) in enumerate(values):
        observed=detector.observe(surprise)
        out.append((
            observed.volatility,observed.alarm,observed.active,
            observed.surprise_z,observed.gradient_conflict,
            observed.rate_proxy,
        ))
        if isinstance(detector,ThreeSignalCUSUM):
            detector.update_posterior_kl(kl)
        detector.update_gradient(_gradient(gradient))
    return out


@pytest.mark.parametrize("proposal",[False,True])
def test_identical_prefix_outputs_cannot_depend_on_future_samples(proposal):
    prefix=[(.1,.0,.5),(.2,.1,.6),(2.,.2,.7),(.3,.05,.5)]
    a=_detector(proposal)
    b=_detector(proposal)
    first_a=_observations(a,prefix)
    first_b=_observations(b,prefix)
    assert first_a==first_b
    # Divergent future distributions begin only after the shared prefix.
    _observations(a,[(0.,0.,.1)]*4)
    _observations(b,[(15.,100.,-12.)]*4)
    assert first_a==first_b


def test_proposal_cusum_current_posterior_kl_does_not_modify_past_alarm():
    cfg=_config(True)
    x=ThreeSignalCUSUM(cfg)
    y=ThreeSignalCUSUM(cfg)
    for detector in (x,y):
        _observations(detector,[(.1,0.,1.),(.3,.2,.8)])
    first_x=x.observe(1.)
    first_y=y.observe(1.)
    assert first_x==first_y
    x.update_posterior_kl(0.)
    y.update_posterior_kl(100.)
    # The KL difference becomes eligible only on the next observe call.
    assert x.steps==y.steps==3
    assert first_x==first_y
    next_x=x.observe(1.)
    next_y=y.observe(1.)
    assert next_x!=next_y


@pytest.mark.parametrize("proposal",[False,True])
def test_causal_detector_checkpoint_replay_does_not_consume_hidden_truth(proposal):
    original=_detector(proposal)
    prefix=[(.1,0.,.4),(.2,.01,.5),(.3,.02,.6),(3.,1.,-1.)]
    _observations(original,prefix)
    state=deepcopy(original.state_dict())
    restored=_detector(proposal)
    restored.load_state_dict(state)
    suffix=[(2.,3.,1.),(.8,.01,-.5),(.4,.03,.1)]
    assert _observations(original,suffix)==_observations(restored,suffix)


@pytest.mark.parametrize("detector_class",[VolatilityDetector,ThreeSignalCUSUM])
def test_detector_public_observe_api_has_no_oracle_argument(detector_class):
    assert set(signature(detector_class.observe).parameters)=={
        "self","surprise"}


def test_metadata_is_not_attached_to_the_learner_facing_batch():
    batch=LearnerBatch(inputs=torch.arange(4.).reshape(2,2),
                       labels=torch.tensor([0,1]))
    evidence_a=EnvironmentTruth(source_domains=torch.tensor([0,0]),
        source_indices=torch.tensor([0,1]),phase="hold",
        transition_index=None,mixture_weight=0.)
    evidence_b=EnvironmentTruth(source_domains=torch.tensor([1,1]),
        source_indices=torch.tensor([5,8]),phase="transition",
        transition_index=4,mixture_weight=.99)
    a=StreamEnvelope(learner=batch,truth=evidence_a)
    b=StreamEnvelope(learner=batch,truth=evidence_b)
    assert a.learner is b.learner
    assert [field.name for field in fields(LearnerBatch)]==[
        "inputs","labels"]
    assert "source_domains" not in vars(a.learner)
    assert "phase" not in vars(b.learner)
    assert "transition_index" not in vars(b.learner)
    torch.testing.assert_close(a.learner.inputs,b.learner.inputs)
    torch.testing.assert_close(a.learner.labels,b.learner.labels)
