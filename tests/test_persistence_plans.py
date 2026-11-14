from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.detector_ablation_plans import (
    plan_persistence_calibration,STAGE_SEEDS,
)


def _source():
    cfg=RunConfig()
    return replace(cfg,model=replace(cfg.model,
        source_architecture="original",initialization="legacy_xavier"),
        bgd=replace(cfg.bgd,backend="original"),
        detector=replace(cfg.detector,mode="proposal_cusum",enabled=False),
        stream=replace(cfg.stream,scenario="stationary",
                       transition_steps=0,total_steps=1000))


def test_persistent_and_instantaneous_threshold_sources_are_independent():
    jobs=plan_persistence_calibration(_source(),stage="threshold")
    assert len(jobs)==6
    assert {j.seed for j in jobs}==set(STAGE_SEEDS["threshold"])
    assert {j.detector.cusum_instantaneous for j in jobs}=={True,False}
    assert all(j.detector.cusum_weights==(1.,0.,0.) for j in jobs)
    assert len({j.output_dir for j in jobs})==6
    for seed in STAGE_SEEDS["threshold"]:
        paired=[j for j in jobs if j.seed==seed]
        assert len(paired)==2
        assert len({(j.stream.training_seed,j.stream.transformation_seed)
                    for j in paired})==1


def test_persistence_planner_rejects_duplicate_modes():
    with pytest.raises(ValueError):
        plan_persistence_calibration(_source(),stage="normalizer",
                                     variants=("persistent","persistent"))


def test_normalizer_and_audit_roles_use_disjoint_seeds():
    normalizers=plan_persistence_calibration(_source(),stage="normalizer")
    audits=plan_persistence_calibration(_source(),stage="passive_audit")
    assert {j.seed for j in normalizers}.isdisjoint(j.seed for j in audits)
