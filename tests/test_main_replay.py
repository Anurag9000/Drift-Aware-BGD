"""Replay is independent of summary metrics and exact source data."""
from dataclasses import replace
import torch
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.replay_main import replay_final_evaluation


@pytest.mark.parametrize("optimizer",["bgd","sgd"])
def test_final_heldout_replay_from_saved_checkpoint(tmp_path,optimizer):
    cfg=RunConfig()
    bgd=replace(cfg.bgd,optimizer=optimizer,mc_samples=1,prediction_samples=1)
    cfg=replace(cfg,bgd=bgd,
        stream=replace(cfg.stream,name="synthetic",num_domains=2,
                       total_steps=6,batch_size=4,transition_steps=2,
                       validation_size=0,max_eval_examples=20),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/optimizer),device="cpu",
        checkpoint_interval=3,evaluation_interval=3)
    train_run(cfg)
    report=replay_final_evaluation(cfg.output_dir)
    assert report["valid"],report["problems"]


def test_replay_detects_wrong_stored_pre_eval_rng(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,
        stream=replace(cfg.stream,name="synthetic",num_domains=2,
                       total_steps=6,batch_size=4,transition_steps=2,
                       validation_size=0,max_eval_examples=20),
        bgd=replace(cfg.bgd,mc_samples=2,prediction_samples=3),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/"rng"),device="cpu",
        checkpoint_interval=3,evaluation_interval=3)
    train_run(cfg)
    checkpoint=tmp_path/"rng"/"training_checkpoint.pt"
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    state["final_eval_rng_start"] = torch.Generator().manual_seed(999).get_state()
    torch.save(state,checkpoint)
    report=replay_final_evaluation(cfg.output_dir)
    assert not report["valid"]
    assert any("reproduced" in x for x in report["problems"])
