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
    configs = planned_configs(reference_config(), stage="proposal_pilot", seeds=(901,))
    assert len(configs) == 12
    assert len({c.digest() for c in configs}) == 12
    assert len({c.output_dir for c in configs}) == 12
    assert {c.diffusion.mode for c in configs} == {
        "none", "proposal_constant", "proposal_global", "proposal_selective"}
    assert {c.stream.transition_steps for c in configs} == {0, 200, 3200}
    assert all(c.seed == 901 for c in configs)
    assert all(c.bgd.backend == "original" and "-Boriginal" in c.output_dir
               for c in configs)


def test_proposal_requires_frozen_reference_not_unrelated_ema():
    with pytest.raises(ValueError):
        planned_configs(RunConfig(), stage="proposal_pilot", seeds=(901,))


def test_confirmatory_proposal_requires_frozen_mean_variance_budget():
    with pytest.raises(ValueError, match="frozen added-variance budget"):
        planned_configs(reference_config(), stage="proposal", seeds=(41,))


def test_confirmatory_proposal_has_60_jobs_per_seed_when_calibrated():
    cfg = reference_config()
    cfg = replace(cfg, diffusion=replace(cfg.diffusion,
                  constant_budget_sha256="a"*64,
                  constant_budget_source_runs=3,
                  constant_budget_source_steps=6000),
                  detector=replace(cfg.detector,
                  calibration_sha256="b"*64,
                  thresholds_calibrated=True,
                  threshold_holdout_runs=3,
                  threshold_holdout_steps=3000,
                  audit_sha256="c"*64,
                  audit_empirically_passed=True,
                  closed_loop_audit_sha256="d"*64,
                  closed_loop_empirically_passed=True))
    jobs = planned_configs(cfg, stage="proposal", seeds=(41,))
    assert len(jobs) == 60
    assert all(j.diffusion.constant_budget_sha256 == "a"*64 for j in jobs)


def test_confirmatory_proposal_rejects_missing_detector_provenance():
    cfg = reference_config()
    cfg = replace(cfg, diffusion=replace(cfg.diffusion,
                  constant_budget_sha256="a"*64))
    with pytest.raises(ValueError, match="frozen detector provenance"):
        planned_configs(cfg, stage="proposal", seeds=(41,))


def test_engineering_pilot_cannot_spend_frozen_scientific_seeds():
    with pytest.raises(ValueError, match="Engineering pilots"):
        planned_configs(reference_config(), stage="proposal_pilot", seeds=(41,))


def test_posterior_detector_incompatible_with_point_estimator():
    cfg = reference_config()
    cfg = replace(cfg, bgd=replace(cfg.bgd, optimizer="sgd",
                  mc_samples=1, prediction_samples=1))
    with pytest.raises(ValueError, match="requires Bayesian BGD"):
        cfg.validate()


def test_proposal_rejects_modern_architecture_as_historical_reference():
    cfg = reference_config()
    cfg = replace(cfg, model=replace(cfg.model, source_architecture="modern"))
    with pytest.raises(ValueError, match="original BGD"):
        planned_configs(cfg, stage="proposal_pilot", seeds=(901,))


def test_proposal_rejects_nonhistorical_model_initialization():
    cfg = reference_config()
    cfg = replace(cfg, model=replace(cfg.model, initialization="pytorch_default"))
    with pytest.raises(ValueError, match="legacy Xavier"):
        planned_configs(cfg, stage="proposal_pilot", seeds=(901,))


def test_confirmatory_proposal_rejects_uncalibrated_stationary_alarm_thresholds():
    cfg = reference_config()
    cfg = replace(cfg,
        diffusion=replace(cfg.diffusion, constant_budget_sha256="a"*64),
        detector=replace(cfg.detector, calibration_sha256="b"*64,
                         thresholds_calibrated=False))
    with pytest.raises(ValueError, match="stationary FPR calibration"):
        planned_configs(cfg, stage="proposal", seeds=(41,))



def test_confirmatory_proposal_rejects_single_stationary_holdout():
    cfg = reference_config()
    cfg = replace(cfg,
        diffusion=replace(cfg.diffusion, constant_budget_sha256="a"*64),
        detector=replace(cfg.detector, calibration_sha256="b"*64,
            thresholds_calibrated=True, threshold_holdout_runs=1,
            threshold_holdout_steps=1000))
    with pytest.raises(ValueError, match=">=3 independent"):
        planned_configs(cfg, stage="proposal", seeds=(41,))


def test_confirmatory_proposal_rejects_three_incomplete_holdouts():
    cfg = reference_config()
    cfg = replace(cfg,
        diffusion=replace(cfg.diffusion, constant_budget_sha256="a"*64),
        detector=replace(cfg.detector, calibration_sha256="b"*64,
            thresholds_calibrated=True, threshold_holdout_runs=3,
            threshold_holdout_steps=2999))
    with pytest.raises(ValueError, match=">=3000"):
        planned_configs(cfg, stage="proposal", seeds=(41,))



def test_confirmatory_requires_no_retuning_audit():
    cfg = reference_config()
    cfg = replace(cfg,
        diffusion=replace(cfg.diffusion,constant_budget_sha256="a"*64),
        detector=replace(cfg.detector,calibration_sha256="b"*64,
            thresholds_calibrated=True,threshold_holdout_runs=3,
            threshold_holdout_steps=3000))
    with pytest.raises(ValueError,match="independently passed stationary"):
        planned_configs(cfg,stage="proposal",seeds=(41,))



def test_confirmatory_rejects_one_seed_process_variance_budget():
    cfg = reference_config()
    cfg = replace(cfg,
        diffusion=replace(cfg.diffusion,
            constant_budget_sha256="a"*64,
            constant_budget_source_runs=1,
            constant_budget_source_steps=2000),
        detector=replace(cfg.detector,
            calibration_sha256="b"*64,
            thresholds_calibrated=True,
            threshold_holdout_runs=3,
            threshold_holdout_steps=3000,
            audit_sha256="c"*64,
            audit_empirically_passed=True,
            closed_loop_audit_sha256="d"*64,
            closed_loop_empirically_passed=True))
    with pytest.raises(ValueError,match=">=3 independent injected-Q"):
        planned_configs(cfg,stage="proposal",seeds=(41,))



def test_confirmatory_requires_closed_loop_feedback_audit():
    cfg=reference_config()
    cfg=replace(cfg,
        diffusion=replace(cfg.diffusion,
            constant_budget_sha256="a"*64,
            constant_budget_source_runs=3,
            constant_budget_source_steps=6000),
        detector=replace(cfg.detector,
            calibration_sha256="b"*64,
            thresholds_calibrated=True,threshold_holdout_runs=3,
            threshold_holdout_steps=3000,
            audit_sha256="c"*64,audit_empirically_passed=True))
    with pytest.raises(ValueError,match="closed-loop stationary feedback audit"):
        planned_configs(cfg,stage="proposal",seeds=(41,))



def test_proposal_scientific_seed_partition_rejects_wrong_role():
    cfg=reference_config()
    with pytest.raises(ValueError,match="predeclared scientific seeds|reserved"):
        planned_configs(cfg,stage="proposal",seeds=(901,))


def test_proposal_pilot_rejects_reuse_of_calibration_or_audit_seeds():
    cfg=reference_config()
    for seed in (9701,9703,9705,9706,9707,9702,9710,9720,9721):
        with pytest.raises(ValueError,match="reserved"):
            planned_configs(cfg,stage="proposal_pilot",seeds=(seed,))


def test_planner_rejects_duplicate_and_empty_seed_lists():
    cfg=reference_config()
    with pytest.raises(ValueError,match="nonempty and unique"):
        planned_configs(cfg,stage="proposal_pilot",seeds=(901,901))
    with pytest.raises(ValueError,match="nonempty and unique"):
        planned_configs(cfg,stage="proposal_pilot",seeds=())
