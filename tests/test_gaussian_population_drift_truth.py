"""Exact Gaussian population (X,Y) drift truth, distinct from latent-source TV."""
from dataclasses import replace
import math
import pytest

from drift_aware_bgd.config import StreamConfig,RunConfig
from drift_aware_bgd.drift_truth import DriftTruth
from drift_aware_bgd.schedule import make_schedule,StepPlan
from drift_aware_bgd.gaussian_benchmark import gaussian_joint_kl_tv
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def config():
    return StreamConfig(name="gaussian",scenario="balanced",
        num_domains=2,total_steps=40,batch_size=8,transition_steps=4,
        gaussian_dim=16,gaussian_train_size=100,gaussian_test_size=60,
        validation_size=30,max_eval_examples=20,
        gaussian_shift_scale=2.0,gaussian_std=1.0)


def test_exact_population_mixture_tv_scales_latent_tv():
    cfg=config()
    reference=gaussian_joint_kl_tv(cfg,0,1)["joint_total_variation"]
    schedule=make_schedule(cfg)
    truth=DriftTruth(cfg,schedule)
    for k in range(cfg.total_steps):
        item=truth.at(k)
        assert item.population_truth_measure=="population_gaussian_joint_xy_tv_per_batch"
        assert item.population_joint_tv==pytest.approx(item.rate*reference,abs=1e-8)
    assert truth.at(0).population_joint_tv==0


def test_no_distribution_shift_means_zero_population_tv():
    cfg=replace(config(),gaussian_shift_scale=0.)
    truth=DriftTruth(cfg,make_schedule(cfg))
    assert all(truth.at(k).population_joint_tv==0 for k in range(cfg.total_steps))


def test_three_source_mixture_is_truthfully_unavailable():
    cfg=replace(config(),num_domains=3,total_steps=42,
                transition_steps=0)
    # Intentionally adjacent A-B and B-C mixtures: three sources are
    # present across the two distributions being compared.
    class FakeSchedule:
        def __init__(self):
            self.steps=[
                StepPlan("transition",0,1,4,4,.5,0),
                StepPlan("transition",1,2,4,4,.5,1),
            ] + [StepPlan("hold",2,2,8,0,0.,None)]*40
        def __len__(self): return len(self.steps)
        def __getitem__(self,i): return self.steps[i]
    info=DriftTruth(cfg,FakeSchedule()).at(1)
    assert info.population_joint_tv is None
    assert info.population_truth_measure=="unavailable_gaussian_joint_mixture_multi_source"


def test_gaussian_truth_is_evaluator_only_and_auditable(tmp_path):
    base=RunConfig()
    cfg=replace(base,model=replace(base.model,input_dim=16),
        stream=replace(config(),total_steps=8,transition_steps=2),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        device="cpu",output_dir=str(tmp_path/"run"),
        checkpoint_interval=4,evaluation_interval=4)
    result=train_run(cfg)
    assert result["status"]=="completed"
    assert result["gaussian_population_rate_tracking"]["status"] in {"ok","stationary"}
    assert validate_run(cfg.output_dir)["valid"]


def test_static_three_domain_mixture_has_exact_zero_population_tv():
    cfg=replace(config(),num_domains=3,total_steps=42,transition_steps=0)
    class FakeSchedule:
        def __init__(self):
            self.steps=[StepPlan("transition",0,1,4,4,.5,0)]*42
        def __len__(self): return len(self.steps)
        def __getitem__(self,i): return self.steps[i]
    truth=DriftTruth(cfg,FakeSchedule()).at(1)
    assert truth.population_joint_tv==0.0
    assert truth.population_truth_measure=="population_gaussian_joint_xy_tv_per_batch"
