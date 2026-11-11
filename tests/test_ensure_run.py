"""Idempotent single-run pipeline stage: exact identity, reuse, resume and refusal.

All tests are tiny synthetic CPU runs; no network downloads or scientific data.
"""
from dataclasses import replace
from pathlib import Path
import json

import pytest

from drift_aware_bgd.cli import main
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.training import train_run


def config_file(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,
        stream=replace(cfg.stream,name="synthetic",scenario="balanced",
            num_domains=2,total_steps=8,batch_size=8,transition_steps=2,
            validation_size=0,max_eval_examples=20),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/"output"),device="cpu",
        checkpoint_interval=4,evaluation_interval=4)
    cfg.validate()
    path=tmp_path/"config.json"
    cfg.save(path)
    return cfg,path


def ensure(path, *, split="validation"):
    main(["ensure-run","--config",str(path),"--eval-split",split])


def test_fresh_ensure_runs_then_reuses_same_valid_artifact(tmp_path):
    cfg,path=config_file(tmp_path)
    ensure(path)
    verdict=validate_run(cfg.output_dir)
    assert verdict["valid"],verdict
    original=json.loads((Path(cfg.output_dir)/"summary.json").read_text())
    ensure(path)
    later=json.loads((Path(cfg.output_dir)/"summary.json").read_text())
    assert original==later
    assert verdict["config_digest"]==cfg.digest()


def test_partial_checkpoint_is_resumed_not_restarted(tmp_path):
    cfg,path=config_file(tmp_path)
    partial=train_run(cfg,eval_split="validation",stop_after=4)
    assert partial["status"]=="partial"
    assert (Path(cfg.output_dir)/"training_checkpoint.pt").exists()
    ensure(path)
    full=validate_run(cfg.output_dir)
    assert full["valid"],full
    assert full["steps"]==8


def test_mismatched_frozen_output_config_is_rejected(tmp_path):
    cfg,path=config_file(tmp_path)
    ensure(path)
    changed=replace(cfg,diffusion=replace(cfg.diffusion,constant_level=0.33))
    changed.save(path)
    with pytest.raises(ValueError,match="different configuration"):
        ensure(path)


def test_completed_artifact_cannot_be_reused_for_other_eval_split(tmp_path):
    cfg,path=config_file(tmp_path)
    ensure(path,split="validation")
    with pytest.raises(ValueError,match="evaluation split"):
        ensure(path,split="test")


def test_existing_partial_without_checkpoint_fails_closed(tmp_path):
    cfg,path=config_file(tmp_path)
    train_run(cfg,eval_split="validation",stop_after=4)
    (Path(cfg.output_dir)/"training_checkpoint.pt").unlink()
    with pytest.raises(RuntimeError,match="without a matching checkpoint"):
        ensure(path)


def test_completed_but_corrupt_trace_is_not_silently_reused(tmp_path):
    cfg,path=config_file(tmp_path)
    ensure(path)
    trace=Path(cfg.output_dir)/"prequential.jsonl"
    rows=trace.read_text().splitlines()
    trace.write_text("\n".join(rows[:-1])+"\n")
    with pytest.raises(ValueError,match="completed artifact is invalid"):
        ensure(path)
