from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.study_planner import plan_study, STUDIES


def test_study_factors_and_methods_are_complete_and_unique():
    base=RunConfig()
    expected={"ramp_shapes":72,"fixed_hold":40,"recurrence":64,"transients":32}
    for study,count in expected.items():
        jobs=plan_study(base,study=study,seeds=(901,902))
        assert len(jobs)==count
        assert len({j.digest() for j in jobs})==count
        assert all(len(make_schedule(j.stream))==j.stream.total_steps for j in jobs)


def test_study_methods_have_exactly_paired_environments():
    jobs=plan_study(RunConfig(),study="ramp_shapes",seeds=(901,))
    grouped={}
    for job in jobs:
        key=(job.stream.transition_steps,job.stream.ramp)
        grouped.setdefault(key,[]).append(job)
    assert len(grouped)==9
    for methods in grouped.values():
        assert {j.diffusion.mode for j in methods}=={
            "none","constant","uniform","selective"}
        assert len({(j.stream.training_seed,j.stream.transformation_seed,
                     j.stream.total_steps,j.stream.batch_size) for j in methods})==1


def test_fixed_hold_does_not_claim_balanced_exposure():
    jobs=plan_study(RunConfig(),study="fixed_hold",seeds=(901,),
                    methods=("none",))
    assert [j.stream.total_steps for j in jobs]==[
        20000,20200,20800,23200,32800]
    assert all(j.stream.scenario=="fixed_hold" for j in jobs)
    assert make_schedule(jobs[-1].stream).exposure_counts()!=(
        make_schedule(jobs[0].stream).exposure_counts())


def test_recurrence_includes_true_old_source_revisits():
    jobs=plan_study(RunConfig(),study="recurrence",seeds=(901,),
                    methods=("none",))
    assert len(jobs)==8
    assert any(e["from_domain"]==1 and e["to_domain"]==0
               for j in jobs for e in make_schedule(j.stream).transitions())


def test_scientific_reservation_requires_frozen_proposal_artifacts():
    with pytest.raises(ValueError, match="frozen calibration"):
        plan_study(RunConfig(),study="ramp_shapes",
                   methods=("none","proposal_selective"))
    with pytest.raises(ValueError):
        plan_study(RunConfig(),study="recurrence",seeds=(901,901))
    with pytest.raises(ValueError):
        plan_study(replace(RunConfig(),bgd=replace(RunConfig().bgd,optimizer="adam",
                                                  mc_samples=1,prediction_samples=1)),
                   study="transients")


def test_gaussian_rate_magnitude_grid_has_complete_pairing():
    from drift_aware_bgd.config import ModelConfig
    base=replace(RunConfig(),model=ModelConfig(input_dim=16),
        stream=replace(RunConfig().stream,name="gaussian",
                       gaussian_dim=16,gaussian_shift_scale=2.0))
    jobs=plan_study(base,study="gaussian_magnitude",seeds=(901,902))
    assert len(jobs)==128
    assert {j.stream.gaussian_shift_scale for j in jobs}=={.5,1.,2.,4.}
    assert {j.stream.transition_steps for j in jobs}=={0,50,200,800}
    assert all(j.stream.name=="gaussian" for j in jobs)
    assert len({j.digest() for j in jobs})==len(jobs)


def test_cifar_corruption_plans_are_complete():
    from drift_aware_bgd.config import ModelConfig
    base=replace(RunConfig(),model=ModelConfig(input_dim=3072,backbone="small_cnn"),
                 stream=replace(RunConfig().stream,name="cifar10"))
    jobs=plan_study(base,study="cifar_corruption",seeds=(901,),
                    methods=("none","selective"))
    assert len(jobs)==60
    assert len({j.digest() for j in jobs})==60
    assert {j.stream.cifar_corruption for j in jobs}=={
        "brightness","contrast","blur","color_shift","fixed_noise"}
    assert {j.stream.severity for j in jobs}=={"mild","strong"}
    assert {j.stream.transition_steps for j in jobs}=={0,200,800}
