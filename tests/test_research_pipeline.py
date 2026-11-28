"""Source-first pipeline receipts, dependencies and false-completion safeguards.

These tests do not execute training or touch real benchmark data.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import pytest

from drift_aware_bgd import research_pipeline as pipeline


def _fixture(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "run_source_first_pipeline.sh").write_text(
        "#!/bin/bash\nexit 0\n")
    monkeypatch.setattr(pipeline, "_source_identity", lambda: "a" * 64)
    calls = []
    def fake_run(argv, **kwargs):
        # runtime_environment also shells out to obtain the fixture repo's
        # HEAD. Keep that read separate from the pipeline execution mock.
        if argv[:2] == ["git", "-C"]:
            return subprocess.CompletedProcess(argv, 1, stdout="",
                                                stderr="fixture is not a git repo")
        assert kwargs["cwd"] == root
        assert kwargs["check"] is True
        calls.append((tuple(argv), dict(kwargs["env"])))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    return root, calls


def test_status_does_not_execute_training_or_mark_anything_passed(tmp_path, monkeypatch):
    root, calls = _fixture(tmp_path, monkeypatch)
    state = pipeline.pipeline_status(root)
    assert all(s["state"] == "not_run" for s in state["stages"])
    assert not calls


def test_verify_receipt_is_idempotent_but_source_changes_fail_closed(tmp_path, monkeypatch):
    root, calls = _fixture(tmp_path, monkeypatch)
    first = pipeline.run_stage(root, "verify", device="cpu")
    assert first["status"] == "passed"
    assert len(calls) == 1
    second = pipeline.run_stage(root, "verify", device="cpu")
    assert first == second
    assert len(calls) == 1
    (root / "scripts" / "run_source_first_pipeline.sh").write_text(
        "#!/bin/bash\nexit 3\n")
    with pytest.raises(ValueError, match="Stale"):
        pipeline.validate_receipt(root, "verify", device="cpu")
    assert pipeline.pipeline_status(root, device="cpu")["stages"][0]["state"] == "invalid"


def test_stage_refuses_missing_upstream_receipt_before_subprocess(tmp_path, monkeypatch):
    root, calls = _fixture(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match="verify"):
        pipeline.run_stage(root, "calibrate", device="cpu")
    assert not calls


def test_calibration_artifact_tampering_invalidates_all_descendants(tmp_path, monkeypatch):
    root, calls = _fixture(tmp_path, monkeypatch)
    pipeline.run_stage(root, "verify", device="cpu")
    def with_calibration(argv, **kwargs):
        if argv[:2] == ["git", "-C"]:
            return subprocess.CompletedProcess(argv, 1, stdout="",
                                                stderr="fixture is not a git repo")
        if argv[-1] == "calibrate":
            for name in pipeline.STAGE_INDEX["calibrate"].outputs:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"code_fingerprint": "a"*64}) + "\n")
        calls.append((tuple(argv), dict(kwargs["env"])))
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(pipeline.subprocess, "run", with_calibration)
    receipt = pipeline.run_stage(root, "calibrate", device="cpu")
    assert receipt["status"] == "passed"
    target = root / pipeline.STAGE_INDEX["calibrate"].outputs[0]
    target.write_text(json.dumps({"code_fingerprint": "a"*64, "tampered": True}))
    with pytest.raises(ValueError, match="artifacts changed"):
        pipeline.validate_receipt(root, "calibrate", device="cpu")
    # Dependent pilot cannot execute using a stale calibrate receipt.
    with pytest.raises(ValueError, match="artifacts changed"):
        pipeline.run_stage(root, "pilot", device="cpu")


def test_pipeline_never_uses_partial_primary_plan_as_complete(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path, monkeypatch)
    path = root / "results" / "plans" / "proposal.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"some": "partial plan"}\n')
    from drift_aware_bgd import experiments, suite_audit
    monkeypatch.setattr(experiments, "read_plan", lambda _: [object()])
    monkeypatch.setattr(suite_audit, "audit_suite",
                        lambda *a, **kw: {"complete": False})
    with pytest.raises(ValueError, match="300-job matrix"):
        pipeline._validate_frozen_artifacts(
            root, pipeline.STAGE_INDEX["primary"])


def test_device_and_stage_ids_are_strict(tmp_path, monkeypatch):
    root, calls = _fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        pipeline.run_stage(root, "unknown")
    with pytest.raises(ValueError):
        pipeline.run_stage(root, "verify", device="tpu")
    assert not calls
