from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.bgd_control_plans import plan_bgd_controls


def test_plain_and_passive_ema_pair_environment():
    jobs=plan_bgd_controls(RunConfig(),seeds=(901,902))
    assert len(jobs)==4
    for seed in (901,902):
        pair=[j for j in jobs if j.seed==seed]
        assert {j.detector.mode for j in pair}=={"off","ema"}
        assert len({(j.stream.training_seed,j.stream.transformation_seed,
                     j.stream.total_steps,j.bgd.backend) for j in pair})==1
        assert all(j.diffusion.mode=="none" for j in pair)


def test_passive_cusum_requires_frozen_calibration():
    with pytest.raises(ValueError,match="calibration"):
        plan_bgd_controls(RunConfig(),seeds=(901,),methods=("bgd_passive_cusum",))


def test_invalid_control_and_seed_rejected():
    with pytest.raises(ValueError):
        plan_bgd_controls(RunConfig(),methods=("bgd_plain","bgd_plain"))
    with pytest.raises(ValueError):
        plan_bgd_controls(RunConfig(),seeds=(901,901))
    with pytest.raises(ValueError):
        plan_bgd_controls(RunConfig(),methods=("unknown",))
