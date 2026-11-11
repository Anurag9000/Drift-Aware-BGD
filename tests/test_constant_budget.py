"""Tests for mean injected-variance budget, source isolation and policy matching."""
import json
import math
import pytest
from drift_aware_bgd.constant_budget import (
    freeze_proposal_constant_budget, load_proposal_constant_budget,
)
from drift_aware_bgd.config import RunConfig


def make_validation(root, *, steps=6, seed=9702, q_values=None, split="validation",
                    method="proposal_selective", fingerprint=None):
    root.mkdir()
    if fingerprint is None:
        from drift_aware_bgd.provenance import source_fingerprint
        fingerprint = source_fingerprint()
    if q_values is None:
        q_values = [0.000001, 0.0000015, 0.000002, 0.0000005, 0.0, 0.0000015]
    config = RunConfig().as_dict()
    config["seed"] = seed
    config["stream"]["training_seed"] = seed
    config["stream"]["total_steps"] = steps
    config["bgd"]["backend"] = "original"
    config["diffusion"]["mode"] = method
    config["detector"]["mode"] = "proposal_cusum"
    config["detector"]["enabled"] = True
    (root/"manifest.json").write_text(json.dumps({
        "status": "completed", "config": config,
        "evaluation_split": split, "config_digest": "digest",
        "code_fingerprint": fingerprint,
    }))
    (root/"summary.json").write_text(json.dumps({
        "status": "completed", "completed_steps": steps,
        "code_fingerprint": fingerprint,
    }))
    (root/"prequential.jsonl").write_text("".join(
        json.dumps({"step": i, "added_variance_mean": q}) + "\n"
        for i, q in enumerate(q_values, 1)
    ))
    return root


def test_exact_injected_variance_budget(tmp_path):
    run = make_validation(tmp_path/"calibration")
    artifact = freeze_proposal_constant_budget([str(run)], str(tmp_path/"frozen.json"),
                                                minimum_steps=6)
    from dataclasses import replace
    cfg = RunConfig()
    cfg = replace(cfg, bgd=replace(cfg.bgd, backend="original"))
    control = load_proposal_constant_budget(str(tmp_path/"frozen.json"), cfg)
    expected = sum([1,1.5,2,0.5,0,1.5]) * 1e-6 / 6
    actual = cfg.bgd.std_init**2 * min(cfg.diffusion.max_added_variance_ratio,
                                       cfg.diffusion.strength*control.constant_level)
    assert math.isclose(actual, expected, rel_tol=1e-8)
    assert len(control.constant_budget_sha256) == 64


@pytest.mark.parametrize("changes", [
    {"seed": 41}, {"split": "test"}, {"method": "none"},
    {"q_values": [0.01]*6}, {"q_values": [float("nan")]*6},
    {"steps": 7},
])
def test_invalid_budget_sources_rejected(tmp_path, changes):
    run = make_validation(tmp_path/"calibration", **changes)
    with pytest.raises((ValueError, TypeError)):
        freeze_proposal_constant_budget([str(run)], str(tmp_path/"budget.json"),
                                        minimum_steps=6)


def test_frozen_budget_parameters_must_match(tmp_path):
    run = make_validation(tmp_path/"calibration")
    freeze_proposal_constant_budget([str(run)], str(tmp_path/"frozen.json"),
                                    minimum_steps=6)
    from dataclasses import replace
    cfg = RunConfig()
    cfg = replace(cfg, bgd=replace(cfg.bgd, backend="original"),
                  diffusion=replace(cfg.diffusion, strength=0.1))
    with pytest.raises(ValueError):
        load_proposal_constant_budget(str(tmp_path/"frozen.json"), cfg)


def test_frozen_budget_never_overwritten(tmp_path):
    run = make_validation(tmp_path/"calibration")
    path = str(tmp_path/"frozen.json")
    freeze_proposal_constant_budget([str(run)], path, minimum_steps=6)
    with pytest.raises(FileExistsError):
        freeze_proposal_constant_budget([str(run)], path, minimum_steps=6)
