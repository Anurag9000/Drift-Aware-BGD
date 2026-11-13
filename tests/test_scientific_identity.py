"""Scientific-condition identity is distinct from run and artifact identity."""
from dataclasses import replace

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.scientific_identity import (
    scientific_condition_id, stochastic_run_id, execution_artifact_id,
)


def test_output_directory_and_checkpoint_frequency_are_not_scientific_factors():
    cfg = RunConfig()
    moved = replace(cfg, output_dir="some/other/location",
                    checkpoint_interval=37, device="cpu")
    assert cfg.digest() != moved.digest()  # legacy checkpoint compatibility
    assert scientific_condition_id(cfg) == scientific_condition_id(moved)
    assert stochastic_run_id(cfg) == stochastic_run_id(moved)


def test_evaluator_cadence_is_part_of_the_scientific_condition():
    cfg = RunConfig()
    altered = replace(cfg, evaluation_interval=125)
    assert scientific_condition_id(cfg) != scientific_condition_id(altered)


def test_environment_and_model_seeds_change_run_not_treatment():
    cfg = RunConfig()
    other = replace(cfg, seed=88, stream=replace(
        cfg.stream, training_seed=89, transformation_seed=90))
    assert scientific_condition_id(cfg) == scientific_condition_id(other)
    assert stochastic_run_id(cfg) != stochastic_run_id(other)


def test_detector_and_diffusion_parameters_change_treatment():
    cfg = RunConfig()
    alter = replace(cfg, diffusion=replace(cfg.diffusion, strength=0.02))
    assert scientific_condition_id(cfg) != scientific_condition_id(alter)
    alter2 = replace(cfg, detector=replace(cfg.detector, alarm_high=0.83))
    assert scientific_condition_id(cfg) != scientific_condition_id(alter2)


def test_execution_evidence_depends_on_data_source_split_and_device():
    cfg = RunConfig()
    kwargs = dict(code_fingerprint="a"*64, evaluation_split="validation",
                  dataset_fingerprints={"train": "b"*64}, resolved_device="cpu")
    baseline = execution_artifact_id(cfg, **kwargs)
    assert baseline == execution_artifact_id(
        replace(cfg, output_dir="moved"), **kwargs)
    for field, value in (
        ("code_fingerprint", "c"*64),
        ("evaluation_split", "test"),
        ("dataset_fingerprints", {"train":"d"*64}),
        ("resolved_device", "cuda:0"),
    ):
        changed = {**kwargs, field: value}
        assert execution_artifact_id(cfg, **changed) != baseline


def test_bad_artifact_provenance_fails_closed():
    cfg = RunConfig()
    kwargs = dict(code_fingerprint="a"*64, evaluation_split="test",
                  dataset_fingerprints={"train": "b"*64}, resolved_device="cpu")
    with pytest.raises(ValueError):
        execution_artifact_id(cfg, **{**kwargs, "code_fingerprint": "bad"})
    with pytest.raises(ValueError):
        execution_artifact_id(cfg, **{**kwargs, "dataset_fingerprints": {}})
    with pytest.raises(ValueError):
        execution_artifact_id(cfg, **{**kwargs, "evaluation_split": "train"})
