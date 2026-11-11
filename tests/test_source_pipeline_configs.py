"""Source-first configuration can execute its calibration stages without oracle labels."""
from pathlib import Path
import json
from drift_aware_bgd.config import RunConfig


def test_stationary_calibration_config_uses_independent_seed():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_stationary_calibration.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9701
    assert cfg.diffusion.mode == "none"
    assert cfg.detector.mode == "proposal_cusum"
    assert not cfg.detector.enabled
    assert cfg.bgd.backend == "original"
    assert cfg.model.source_architecture == "original"


def test_budget_calibration_source_is_distinct_and_valid():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9702
    assert cfg.seed not in {41,42,43,44,45,901,9701}
    assert cfg.stream.scenario == "balanced"
    assert cfg.diffusion.mode == "proposal_selective"
    assert cfg.bgd.backend == "original"
    assert cfg.model.source_architecture == "original"
    assert cfg.stream.total_steps == 2000


def test_historical_reference_is_a_distinct_2019_protocol():
    p = Path(__file__).resolve().parents[1]/"configs"/"original_paper_continuous_10domain.json"
    cfg = RunConfig.load(p)
    assert cfg.stream.scenario == "paper_profile"
    assert cfg.stream.total_steps == 200*469
    assert cfg.stream.num_domains == 10
    assert cfg.stream.validation_size == 0
    assert cfg.seed == cfg.stream.transformation_seed == 2019


def test_independent_stationary_threshold_holdout_config():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_stationary_threshold.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9703
    assert cfg.seed not in {41,42,43,44,45,901,9701,9702}
    assert cfg.stream.scenario == "stationary"
    assert cfg.detector.mode == "proposal_cusum" and not cfg.detector.enabled
    assert cfg.bgd.backend == "original"
