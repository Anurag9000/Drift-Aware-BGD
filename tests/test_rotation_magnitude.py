from dataclasses import replace
import pytest
import math
import torch
from drift_aware_bgd.config import StreamConfig, RunConfig
from drift_aware_bgd.data import DomainTransformer
from drift_aware_bgd.schedule import make_schedule
from drift_aware_bgd.drift_truth import DriftTruth
from drift_aware_bgd.study_planner import plan_study


def test_explicit_rotation_endpoints_override_severity():
    cfg=StreamConfig(name="rotated",num_domains=3,rotation_angles=(0.,15.,45.),
                     total_steps=18,transition_steps=2)
    transforms=DomainTransformer(cfg)
    assert transforms.angles==[0.,15.,45.]
    assert DomainTransformer(replace(cfg,severity="mild")).angles==[0.,15.,45.]


def test_continuous_truth_uses_exact_angle_sequence():
    cfg=StreamConfig(name="continuous_rotation",scenario="trajectory",
                     num_domains=3,rotation_angles=(0.,20.,70.),
                     total_steps=18,transition_steps=2)
    schedule=make_schedule(cfg)
    truth=DriftTruth(cfg,schedule)
    index=next(i for i,step in enumerate(schedule.steps)
               if step.phase=="transition" and step.from_domain==1)
    expected=(1.-schedule[index].weight)*20.+schedule[index].weight*70.
    assert math.isclose(truth.at(index).rotation_degrees,expected)
    assert truth.at(index).measure=="normalized_rotation_degrees_per_batch"


@pytest.mark.parametrize("angles",[(0.,15.),(0.,float("nan"),45.),
                                    (0.,370.,45.)])
def test_invalid_rotation_angle_settings_rejected(angles):
    cfg=StreamConfig(name="rotated",num_domains=3,
                     rotation_angles=angles,total_steps=18,transition_steps=2)
    with pytest.raises(ValueError):
        cfg.validate()


def test_rotation_rate_magnitude_factorial():
    cfg=replace(RunConfig(),stream=replace(RunConfig().stream,name="rotated"))
    jobs=plan_study(cfg,study="rotation_magnitude",seeds=(901,),
                    methods=("none","selective"))
    assert len(jobs)==32
    assert {j.stream.rotation_angles[-1] for j in jobs}=={15.,30.,60.,90.}
    assert {j.stream.transition_steps for j in jobs}=={0,50,200,800}
    assert all(j.stream.name=="rotated" for j in jobs)
