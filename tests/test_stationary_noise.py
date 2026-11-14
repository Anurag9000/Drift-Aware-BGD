"""Checkpointed, stationary stochastic corruption as a detector negative control."""
from dataclasses import replace

import pytest
import torch

from drift_aware_bgd.config import RunConfig, StreamConfig
from drift_aware_bgd.data import TaskFreeStream,make_synthetic
from drift_aware_bgd.drift_truth import DriftTruth
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.study_planner import plan_study


def _config():
    return StreamConfig(
        name="synthetic", scenario="stationary_noise",num_domains=2,
        stationary_domain=0,stationary_noise_std=.1,
        total_steps=8,transition_steps=0,batch_size=6,
        training_seed=901)


def test_stationary_noise_is_not_a_true_source_change():
    cfg=_config()
    schedule=make_schedule(cfg)
    assert len(schedule)==cfg.total_steps
    assert schedule.exposure_counts()==[cfg.total_steps*cfg.batch_size,0]
    truth=DriftTruth(cfg,schedule)
    assert all(truth.at(i).rate==0. for i in range(len(schedule)))
    assert all(truth.at(i).measure==
               "latent_source_id_total_variation_per_batch"
               for i in range(len(schedule)))


def test_stationary_noise_is_seeded_and_checkpoint_reproducible():
    cfg=_config()
    train,_,_=make_synthetic(cfg)
    first=TaskFreeStream(cfg,*train)
    for _ in range(3):
        first.next_batch()
    frozen=first.state_dict()
    assert "noise_rng_state" in frozen
    expected=[first.next_batch() for _ in range(4)]
    resumed=TaskFreeStream(cfg,*train)
    resumed.load_state_dict(frozen)
    observed=[resumed.next_batch() for _ in range(4)]
    for a,b in zip(expected,observed):
        assert torch.equal(a.learner.inputs,b.learner.inputs)
        assert torch.equal(a.learner.labels,b.learner.labels)
        assert torch.equal(a.truth.source_domains,b.truth.source_domains)


def test_noise_modifies_observations_but_not_labels_or_source_ids():
    cfg=_config()
    train,_,_=make_synthetic(cfg)
    noisy=TaskFreeStream(cfg,*train).next_batch()
    clean_cfg=replace(cfg,scenario="stationary",stationary_noise_std=0.)
    clean=TaskFreeStream(clean_cfg,*train).next_batch()
    assert torch.equal(noisy.learner.labels,clean.learner.labels)
    assert torch.equal(noisy.truth.source_domains,clean.truth.source_domains)
    assert not torch.equal(noisy.learner.inputs,clean.learner.inputs)
    assert set(vars(noisy.learner))=={"inputs","labels"}


@pytest.mark.parametrize("scenario,std",[
    ("stationary_noise",0.),("balanced",.1),
    ("stationary",-0.1),("stationary_noise",float("nan")),
])
def test_invalid_stationary_noise_configuration_rejected(scenario,std):
    with pytest.raises(ValueError):
        replace(_config(),scenario=scenario,stationary_noise_std=std).validate()


def test_independent_stationary_noise_magnitudes_have_complete_plans():
    base=replace(RunConfig(),stream=_config())
    # Planning starts from an ordinary validated default (noise off).
    base=replace(base,stream=replace(base.stream,
        scenario="stationary",stationary_noise_std=0.))
    jobs=plan_study(base,study="stationary_noise",seeds=(901,902))
    assert len(jobs)==24
    assert {j.stream.stationary_noise_std for j in jobs}=={.05,.10,.20}
    assert all(j.stream.scenario=="stationary_noise" for j in jobs)
    assert len({j.digest() for j in jobs})==len(jobs)
