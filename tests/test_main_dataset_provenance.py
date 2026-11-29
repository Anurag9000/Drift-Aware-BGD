"""Protect main BGD result identities against dataset changes and trace tampering."""
from dataclasses import replace
import json
import pytest
import torch

from drift_aware_bgd.data_integrity import (
    dataset_fingerprints, split_content_sha256,
)
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def test_order_and_data_bytes_are_part_of_content_hash():
    x = torch.tensor([[0, 1], [2, 3]], dtype=torch.uint8)
    y = torch.tensor([0, 1], dtype=torch.long)
    initial = split_content_sha256("train", (x, y))
    assert initial == split_content_sha256("train", (x.clone(), y.clone()))
    assert initial != split_content_sha256("validation", (x, y))
    assert initial != split_content_sha256("train", (x.flip(0), y))
    assert initial != split_content_sha256("train", (x, y.flip(0)))
    assert initial != split_content_sha256("train", (x.float(), y))
    assert initial != split_content_sha256("train", (x, y.to(torch.int32)))


def test_split_fingerprints_are_independent():
    x = torch.tensor([[0], [1]], dtype=torch.uint8)
    y = torch.tensor([0, 1])
    a = dataset_fingerprints((x, y), (x, y), (x, y))
    b = dataset_fingerprints((x, y), (x+1, y), (x, y))
    assert set(a) == {"train", "validation", "test"}
    assert a["train"] == b["train"]
    assert a["validation"] != b["validation"]
    assert a["test"] == b["test"]


def test_empty_multidimensional_split_has_stable_content_fingerprint():
    images = torch.empty((0, 3, 28, 28), dtype=torch.uint8)
    labels = torch.empty((0,), dtype=torch.long)
    first = split_content_sha256("validation", (images, labels))
    assert first == split_content_sha256("validation", (images.clone(), labels.clone()))
    assert first != split_content_sha256("test", (images, labels))
    assert first != split_content_sha256(
        "validation", (torch.empty((0, 1, 28, 28), dtype=torch.uint8), labels)
    )


def test_invalid_dataset_pair_is_rejected():
    x = torch.zeros(3, 2)
    with pytest.raises(ValueError):
        split_content_sha256("train", (x, torch.zeros(2)))


def _tiny_config(tmp_path):
    cfg = RunConfig()
    return replace(
        cfg,
        stream=replace(cfg.stream, name="synthetic", num_domains=2,
                       total_steps=6, batch_size=4, transition_steps=2,
                       validation_size=0, max_eval_examples=20),
        bgd=replace(cfg.bgd, mc_samples=1, prediction_samples=1),
        detector=replace(cfg.detector, warmup_steps=2),
        device="cpu", output_dir=str(tmp_path/"run"),
        evaluation_interval=3, checkpoint_interval=3,
    )


def test_completed_scientific_run_records_dataset_identity(tmp_path):
    cfg = _tiny_config(tmp_path)
    train_run(cfg)
    assert validate_run(cfg.output_dir)["valid"]
    with open(tmp_path/"run"/"manifest.json") as f:
        manifest = json.load(f)
    with open(tmp_path/"run"/"summary.json") as f:
        summary = json.load(f)
    hashes = manifest["dataset_fingerprints"]
    assert set(hashes) == {"train", "validation", "test"}
    assert hashes == summary["dataset_fingerprints"]
    assert manifest["scientific_condition_id"] == summary["scientific_condition_id"]
    assert manifest["execution_artifact_id"] == summary["execution_artifact_id"]
    assert manifest["stochastic_run_id"] == summary["stochastic_run_id"]


def test_main_run_rejects_mutated_source_split_identity(tmp_path):
    cfg = _tiny_config(tmp_path)
    train_run(cfg, stop_after=3)
    manifest_path = tmp_path/"run"/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset_fingerprints"]["train"] = "0"*64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Dataset contents changed"):
        train_run(cfg, resume=True)


def test_validator_rejects_mismatched_dataset_summary(tmp_path):
    cfg = _tiny_config(tmp_path)
    train_run(cfg)
    summary_path = tmp_path/"run"/"summary.json"
    summary = json.loads(summary_path.read_text())
    summary["dataset_fingerprints"]["train"] = "0"*64
    summary_path.write_text(json.dumps(summary))
    assert not validate_run(cfg.output_dir)["valid"]
