from dataclasses import replace
import json
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.detector_calibration import (fit_stationary_detector,
    load_detector_calibration)
from drift_aware_bgd.training import train_run

def test_stationary_validation_can_calibrate_without_task_labels(tmp_path):
    base=RunConfig()
    stream=replace(base.stream,scenario="stationary",name="synthetic",
                   num_domains=2,total_steps=12,transition_steps=0,
                   batch_size=8,validation_size=0,max_eval_examples=10)
    cfg=replace(base,stream=stream,bgd=replace(base.bgd,mc_samples=1,
                 prediction_samples=1),detector=replace(base.detector,warmup_steps=2),
                 output_dir=str(tmp_path/"stationary"),device="cpu",
                 evaluation_interval=4,checkpoint_interval=4)
    train_run(cfg,eval_split="validation",download=False)
    out=tmp_path/"fit.json"
    report=fit_stationary_detector([cfg.output_dir],output=out,
        min_observations=1,target_false_alarms_per_1000=1000)
    assert report["split"]=="validation"
    target=replace(cfg,stream=replace(cfg.stream,scenario="balanced",
                   total_steps=12,transition_steps=2),
                   output_dir=str(tmp_path/"changed"))
    assert load_detector_calibration(out,target).enabled

def test_calibration_rejects_test_split(tmp_path):
    base=RunConfig()
    cfg=replace(base,stream=replace(base.stream,name="synthetic",
        scenario="stationary",num_domains=2,total_steps=8,transition_steps=0,
        batch_size=6,validation_size=0,max_eval_examples=10),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        output_dir=str(tmp_path/"testsplit"),device="cpu",
        evaluation_interval=4,checkpoint_interval=4)
    train_run(cfg,eval_split="test",download=False)
    with pytest.raises(ValueError,match="validation"):
        fit_stationary_detector([cfg.output_dir],
            output=tmp_path/"bad.json",min_observations=1)
