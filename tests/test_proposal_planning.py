"""Frozen original-backed proposal matrix must remain separate from legacy jobs."""
from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import planned_configs

CAL = {key: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
       for key in ("surprise", "kl", "conflict")}


def reference_config():
    cfg = RunConfig()
    return replace(cfg,
       bgd=replace(cfg.bgd, backend="original"),
       model=replace(cfg.model, source_architecture="original",
                     initialization="legacy_xavier"),
       detector=replace(cfg.detector, mode="proposal_cusum",
                        calibration=CAL, enabled=True))


def test_proposal_pilot_is_twelve_distinct_original_source_jobs():
    configs = planned_configs(reference_config(), stage="proposal_pilot", seeds=(41,))
    assert len(configs) == 12
    assert len({c.digest() for c in configs}) == 12
    assert len({c.output_dir for c in configs}) == 12
    assert {c.diffusion.mode for c in configs} == {
        "none", "proposal_constant", "proposal_global", "proposal_selective"}
    assert {c.stream.transition_steps for c in configs} == {0, 200, 3200}
    assert all(c.bgd.backend == "original" and "-Boriginal" in c.output_dir
               for c in configs)


def test_proposal_requires_frozen_reference_not_unrelated_ema():
    with pytest.raises(ValueError):
        planned_configs(RunConfig(), stage="proposal_pilot", seeds=(41,))
