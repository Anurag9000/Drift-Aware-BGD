from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.gate_study_planner import plan_gate_study


def _reference():
    cfg=RunConfig()
    cal={k:{"median":0.,"mad":1.,"scale_floor":1e-6}
         for k in ("surprise","kl","conflict")}
    return replace(cfg,
        model=replace(cfg.model,source_architecture="original",
                      initialization="legacy_xavier"),
        bgd=replace(cfg.bgd,backend="original"),
        detector=replace(cfg.detector,mode="proposal_cusum",enabled=True,
            calibration=cal,calibration_sha256="a"*64,
            thresholds_calibrated=True,audit_empirically_passed=True,
            audit_sha256="b"*64,
            closed_loop_empirically_passed=True,
            closed_loop_audit_sha256="c"*64))


@pytest.mark.parametrize("study,per_seed",[
    ("gate_shapes",54),("gate_floor",3),("gate_strength",6),
    ("gate_power",4),("gate_threshold",3)])
def test_complete_focus_gate_plans(study,per_seed):
    jobs=plan_gate_study(_reference(),study=study,seeds=(901,902))
    assert len(jobs)==per_seed*2
    assert len({j.digest() for j in jobs})==len(jobs)
    assert all(j.diffusion.mode.startswith("proposal_") for j in jobs)
    assert all(j.detector.enabled and j.bgd.backend=="original" for j in jobs)


def test_gate_shapes_share_environment_within_each_factor():
    jobs=plan_gate_study(_reference(),study="gate_shapes",seeds=(901,))
    matched={}
    for job in jobs:
        key=(job.stream.transition_steps,job.stream.severity)
        matched.setdefault(key,[]).append(job)
    assert len(matched)==9
    for group in matched.values():
        assert len(group)==6
        assert len({(x.stream.training_seed,x.stream.transformation_seed,
                     x.stream.total_steps) for x in group})==1


def test_missing_frozen_audit_prevents_gate_plan():
    cfg=_reference()
    bad=replace(cfg,detector=replace(cfg.detector,
                 closed_loop_empirically_passed=False))
    with pytest.raises(ValueError,match="frozen CUSUM audits"):
        plan_gate_study(bad,study="gate_shapes")
    with pytest.raises(ValueError):
        plan_gate_study(cfg,study="gate_shapes",seeds=(901,901))
