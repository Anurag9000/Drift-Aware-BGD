"""Tiny real Track B training and integrity checks, independent of datasets."""
from dataclasses import replace
from pathlib import Path
import json
import pytest
import torch
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def make_cfg(path,device,case):
    base=RunConfig()
    bgd=replace(base.bgd,backend="original",std_init=.015,mean_eta=.01,mc_samples=2,prediction_samples=2)
    stream=replace(base.stream,name="synthetic",scenario="balanced",num_domains=2,
                   total_steps=8,batch_size=4,transition_steps=2,validation_size=0,max_eval_examples=20)
    model=replace(base.model,hidden_dim=8)
    detector=replace(base.detector,mode="off",enabled=False)
    if case in {"frozen_std","uniform_mean","mean_only"}:bgd=replace(bgd,track_b_variant=case)
    elif case=="antithetic":bgd=replace(bgd,track_b_sampling=case)
    elif case=="fp64":bgd=replace(bgd,track_b_precision="float64")
    elif case=="passive":detector=replace(detector,mode="proposal_cusum",record_full_posterior_kl=True)
    elif case=="updates":bgd=replace(bgd,track_b_record_updates=True)
    elif case=="corruption":
        stream=replace(stream,scenario="stationary",transition_steps=0,track_b_label_rate=1.,track_b_label_start=2,track_b_label_steps=2)
    elif case in {"nuisance_covariate","conditional_cycle"}:
        stream=replace(stream,name="gaussian",gaussian_dim=16,gaussian_train_size=100,
                       gaussian_test_size=50,validation_size=50,track_b_gaussian_kind=case)
        model=replace(model,input_dim=16)
    return replace(base,bgd=bgd,stream=stream,model=model,detector=detector,
                   diffusion=replace(base.diffusion,mode="none"),device=device,output_dir=str(path),
                   evaluation_interval=2,checkpoint_interval=4)


CASES=("standard","frozen_std","uniform_mean","mean_only","antithetic","fp64","passive","updates","corruption","nuisance_covariate","conditional_cycle")


def run_case(path,device,case):
    cfg=make_cfg(path,device,case)
    result=train_run(cfg,download=False)
    verdict=validate_run(path)
    assert result["status"]=="completed" and verdict["valid"], verdict
    if case=="corruption":
        rows=[json.loads(x) for x in (Path(path)/"environment_truth.jsonl").read_text().splitlines()]
        assert [r["track_b_corrupted_labels"] for r in rows]==[0,0,4,4,0,0,0,0]
    return result


@pytest.mark.parametrize("case",CASES)
def test_track_b_real_training(tmp_path,case):
    run_case(tmp_path/"run","cpu",case)


def test_passive_and_instrumentation_no_training_feedback(tmp_path):
    for case in ("standard","passive","updates"):
        run_case(tmp_path/case,"cpu",case)
    def state(case):
        return torch.load(tmp_path/case/"training_checkpoint.pt",map_location="cpu",weights_only=False)["model"]
    base=state("standard")
    for case in ("passive","updates"):
        other=state(case)
        assert base.keys()==other.keys()
        for k in base:torch.testing.assert_close(base[k],other[k],rtol=0,atol=0)
