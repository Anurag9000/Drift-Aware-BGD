from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig,ModelConfig,BGDConfig,DetectorConfig
from drift_aware_bgd.detector_ablation_plans import (
    SIGNAL_VARIANTS,STAGE_SEEDS,plan_detector_calibration,
)


def _base():
    cfg=RunConfig()
    return replace(cfg,model=replace(cfg.model,
        source_architecture="original",initialization="legacy_xavier"),
        bgd=replace(cfg.bgd,backend="original"),
        detector=replace(cfg.detector,mode="proposal_cusum",enabled=False),
        stream=replace(cfg.stream,scenario="stationary",transition_steps=0,
                       total_steps=1000))


def test_all_signal_subsets_get_separate_stationary_sources():
    result=plan_detector_calibration(_base(),stage="threshold")
    assert len(result)==7*3
    assert len({r.digest() for r in result})==21
    assert {r.seed for r in result}==set(STAGE_SEEDS["threshold"])
    assert all(not r.detector.enabled and r.diffusion.mode=="none" for r in result)
    assert {r.detector.cusum_weights for r in result}==set(SIGNAL_VARIANTS.values())


def test_normalizer_and_audit_seeds_are_disjoint():
    a=plan_detector_calibration(_base(),stage="normalizer")
    b=plan_detector_calibration(_base(),stage="passive_audit")
    assert {j.seed for j in a}.isdisjoint(j.seed for j in b)
    assert len(a)==7 and len(b)==14


def test_no_hidden_task_adapter_or_training_method_allowed():
    bad=replace(_base(),model=replace(_base().model,source_architecture="modern"))
    with pytest.raises(ValueError):
        plan_detector_calibration(bad,stage="normalizer")
    with pytest.raises(ValueError):
        plan_detector_calibration(_base(),stage="normalizer",variants=("full","full"))
    with pytest.raises(ValueError):
        plan_detector_calibration(_base(),stage="calibrate")


def test_single_selected_variant_preserves_frozen_weight_tuple():
    result=plan_detector_calibration(_base(),stage="normalizer",
        variants=("surprise_gradient",),seeds=(9719,))
    assert len(result)==1
    assert result[0].detector.cusum_weights==(.5,0.,.5)
