from dataclasses import replace
import json
from pathlib import Path
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run, planned_configs


def small_config(path: Path):
    base = RunConfig()
    return replace(base, stream=replace(base.stream, name="synthetic",
                   num_domains=2, total_steps=8, transition_steps=2,
                   batch_size=6, validation_size=0, max_eval_examples=10),
                   bgd=replace(base.bgd, mc_samples=1, prediction_samples=1),
                   detector=replace(base.detector, warmup_steps=2),
                   diffusion=replace(base.diffusion, mode="selective"),
                   output_dir=str(path), device="cpu",
                   evaluation_interval=4, checkpoint_interval=4)


def test_full_synthetic_end_to_end(tmp_path):
    cfg = small_config(tmp_path/"full")
    result = train_run(cfg)
    assert result["status"] == "completed"
    assert result["training_backwards"] == 8
    assert result["stream_examples"] == 48
    assert validate_run(cfg.output_dir)["valid"]


def test_partial_resume_equal_to_uninterrupted(tmp_path):
    cfg_a = small_config(tmp_path/"one")
    cfg_b = replace(cfg_a, output_dir=str(tmp_path/"two"))
    a = train_run(cfg_a, stop_after=4)
    assert a["status"] == "partial"
    assert not validate_run(cfg_a.output_dir)["valid"]
    resumed = train_run(cfg_a, resume=True)
    full = train_run(cfg_b)
    assert resumed["status"] == "completed"
    assert full["status"] == "completed"
    rows_a = (Path(cfg_a.output_dir)/"prequential.jsonl").read_text()
    rows_b = (Path(cfg_b.output_dir)/"prequential.jsonl").read_text()
    assert rows_a == rows_b
    eval_a = (Path(cfg_a.output_dir)/"evaluations.jsonl").read_text()
    eval_b = (Path(cfg_b.output_dir)/"evaluations.jsonl").read_text()
    assert eval_a == eval_b


def test_planner_does_not_execute(tmp_path):
    cfg = replace(RunConfig(), output_dir=str(tmp_path/"runs"))
    jobs = planned_configs(cfg, stage="pilot", seeds=(42,))
    assert len(jobs) == 12
    assert len({job.digest() for job in jobs}) == 12
    assert not Path(cfg.output_dir).exists()
