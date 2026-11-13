from dataclasses import replace
import math
import pytest
import torch
from drift_aware_bgd.config import RunConfig,StreamConfig
from drift_aware_bgd.gaussian_benchmark import load_gaussian,gaussian_joint_kl_tv
from drift_aware_bgd.data import TaskFreeStream,build_eval_sets
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def _stream():
    return StreamConfig(name="gaussian",num_domains=2,total_steps=6,
        batch_size=4,transition_steps=2,gaussian_dim=16,
        gaussian_train_size=100,gaussian_test_size=60,
        validation_size=30,max_eval_examples=20,
        training_seed=117,gaussian_std=1.,gaussian_shift_scale=2.)


def test_exact_population_distance():
    cfg=_stream()
    result=gaussian_joint_kl_tv(cfg,0,1)
    assert math.isclose(result["joint_kl"],2.)
    assert math.isclose(result["joint_total_variation"],
                        math.erf(1/math.sqrt(2)))
    assert gaussian_joint_kl_tv(cfg,1,1)["joint_kl"]==0.


def test_gaussian_seeded_data_and_shift():
    cfg=_stream()
    data=load_gaussian(cfg)
    duplicate=load_gaussian(cfg)
    assert all(torch.equal(a[0],b[0]) and torch.equal(a[1],b[1])
               for a,b in zip(data,duplicate))
    stream=TaskFreeStream(cfg,*data[0])
    batch=stream.next_batch()
    assert batch.learner.inputs.shape==(4,16)
    assert set(vars(batch.learner))=={"inputs","labels"}
    evals=build_eval_sets(cfg,data[1])
    shift=evals[1][0]-evals[0][0]
    assert torch.allclose(shift,torch.tensor([2.]+[0.]*15).expand_as(shift))


@pytest.mark.parametrize("field,value",[
    ("gaussian_dim",8),("gaussian_std",0.),("gaussian_train_size",5)])
def test_invalid_gaussian_spec(field,value):
    with pytest.raises(ValueError):
        replace(_stream(),**{field:value}).validate()


def test_full_gaussian_synthetic_cpu_pipeline(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,model=replace(cfg.model,input_dim=16),
        stream=_stream(),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        device="cpu",output_dir=str(tmp_path/"gaussian"),
        checkpoint_interval=3,evaluation_interval=3)
    summary=train_run(cfg)
    assert summary["status"]=="completed"
    audit=validate_run(cfg.output_dir)
    assert audit["valid"],audit
