"""The actual completed training checkpoint is part of scientific evidence."""
from dataclasses import replace
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.trace_integrity import file_record
from drift_aware_bgd.training import train_run


def _tiny_job(tmp_path):
    cfg=RunConfig()
    return replace(
        cfg,
        model=replace(cfg.model,hidden_dim=12,
                      source_architecture="modern",
                      initialization="pytorch_default"),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1,
                    backend="independent"),
        detector=replace(cfg.detector,mode="off",enabled=False),
        diffusion=replace(cfg.diffusion,mode="none"),
        stream=replace(cfg.stream,name="synthetic",
                       scenario="stationary",stationary_domain=0,
                       num_domains=2,total_steps=2,batch_size=4,
                       transition_steps=0),
        seed=9001,
        checkpoint_interval=1,
        evaluation_interval=1,
        output_dir=str(tmp_path/"scientific_run"),
    )


def test_final_checkpoint_is_attested_and_tampering_fails_validation(tmp_path):
    cfg=_tiny_job(tmp_path)
    report=train_run(cfg,data_root=str(tmp_path/"data"),
                     download=False,eval_split="validation")
    root=tmp_path/"scientific_run"
    recorded=report["completed_checkpoint_record"]
    assert recorded==file_record(root/"training_checkpoint.pt")
    manifest=json.loads((root/"manifest.json").read_text())
    summary=json.loads((root/"summary.json").read_text())
    assert manifest["completed_checkpoint_record"]==recorded
    assert summary["completed_checkpoint_record"]==recorded
    valid=validate_run(root)
    assert valid["valid"],valid["problems"]
    with (root/"training_checkpoint.pt").open("ab") as file:
        file.write(b"checkpoint tamper after publication")
    invalid=validate_run(root)
    assert not invalid["valid"]
    assert any("Final checkpoint SHA256/length mismatch" in issue
               for issue in invalid["problems"])


def test_checkpoint_file_stream_digest_rejects_empty_or_invalid_block(tmp_path):
    checkpoint=tmp_path/"checkpoint.pt"
    with pytest.raises(FileNotFoundError):
        file_record(checkpoint)
    checkpoint.write_bytes(b"")
    with pytest.raises(ValueError,match="cannot be empty"):
        file_record(checkpoint)
    checkpoint.write_bytes(b"training" * 100)
    assert file_record(checkpoint,chunk_bytes=7)==file_record(checkpoint)
    with pytest.raises(ValueError):
        file_record(checkpoint,chunk_bytes=0)
    with pytest.raises(ValueError):
        file_record(checkpoint,chunk_bytes=True)
