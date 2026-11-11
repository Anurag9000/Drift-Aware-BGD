"""Tiny smoke cases must not reuse wrong-but-valid completed results."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import pytest

from drift_aware_bgd.training import train_run


def source_script():
    path=Path(__file__).resolve().parents[1]/"scripts"/"smoke_suite.py"
    spec=importlib.util.spec_from_file_location("_smoke_suite_identity_test",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_valid_smoke_reuse_requires_identical_planned_config(tmp_path):
    script=source_script()
    cfg=script.small_config(tmp_path/"smoke","balanced","none")
    cfg=replace(cfg,stream=replace(cfg.stream,total_steps=8),
                evaluation_interval=4,checkpoint_interval=4)
    train_run(cfg,eval_split="test")
    assert script.valid_existing_smoke_or_fail(cfg)
    conflicting=replace(cfg,diffusion=replace(cfg.diffusion,constant_level=0.2))
    assert conflicting.digest()!=cfg.digest()
    with pytest.raises(RuntimeError,match="DIFFERENT configuration"):
        script.valid_existing_smoke_or_fail(conflicting)


def test_smoke_reuse_false_for_fresh_unseen_output(tmp_path):
    script=source_script()
    cfg=script.small_config(tmp_path/"fresh","balanced","none")
    assert script.valid_existing_smoke_or_fail(cfg) is False
