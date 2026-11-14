"""Independently frozen CUSUM policy ablation matrices; no training."""
from dataclasses import replace
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.detector_treatment_plans import (
    plan_cusum_treatments,detector_policy_label,
)


def _frozen():
    base=RunConfig()
    cal={signal:{"median":1.,"mad":.1,"scale_floor":1e-6}
         for signal in ("surprise","kl","conflict")}
    return replace(base,
        model=replace(base.model,source_architecture="original",
                      initialization="legacy_xavier"),
        bgd=replace(base.bgd,backend="original"),
        detector=replace(base.detector,enabled=True,mode="proposal_cusum",
             calibration=cal,calibration_sha256="a"*64,
             thresholds_calibrated=True,threshold_holdout_runs=3,
             threshold_holdout_steps=3000,
             audit_empirically_passed=True,audit_sha256="b"*64,
             closed_loop_empirically_passed=True,
             closed_loop_audit_sha256="c"*64),
        stream=replace(base.stream,name="permuted",scenario="balanced"))


def test_complete_rate_severity_methods_and_seed_pairing():
    jobs=plan_cusum_treatments(_frozen(),variant="surprise_kl",
                                seeds=(901,902),
                                rates=(0,200),severities=("mild","strong"))
    assert len(jobs)==16
    assert len({j.digest() for j in jobs})==16
    groups={}
    for job in jobs:
        key=(job.seed,job.stream.transition_steps,job.stream.severity)
        groups.setdefault(key,[]).append(job)
    assert len(groups)==8
    for items in groups.values():
        assert {x.diffusion.mode for x in items}=={"none","proposal_selective"}
        assert len({(x.stream.training_seed,x.stream.transformation_seed,
                     x.stream.total_steps,x.detector.calibration_sha256)
                    for x in items})==1


def test_instantaneous_and_persistent_policies_have_distinct_ids():
    base=_frozen()
    instant=replace(base,detector=replace(base.detector,
        cusum_instantaneous=True,calibration_sha256="d"*64))
    a=detector_policy_label(base)["policy_identity"]
    b=detector_policy_label(instant)["policy_identity"]
    assert a!=b


def test_frozen_audit_and_independent_thresholds_are_required():
    cfg=_frozen()
    bad=replace(cfg,detector=replace(cfg.detector,
        closed_loop_empirically_passed=False))
    with pytest.raises(ValueError,match="frozen"):
        plan_cusum_treatments(bad,variant="full")
    bad=replace(cfg,detector=replace(cfg.detector,
        threshold_holdout_runs=2))
    with pytest.raises(ValueError,match="frozen"):
        plan_cusum_treatments(bad,variant="full")


def test_forbidden_confirmatory_seed_and_invalid_labels_fail():
    cfg=_frozen()
    with pytest.raises(ValueError,match="reserved"):
        plan_cusum_treatments(cfg,variant="full",seeds=(41,))
    with pytest.raises(ValueError):
        plan_cusum_treatments(cfg,variant="../escape")
    with pytest.raises(ValueError):
        plan_cusum_treatments(cfg,variant="full",methods=("proposal_constant",))
    with pytest.raises(ValueError):
        plan_cusum_treatments(cfg,variant="full",rates=(201,))


def test_comparable_job_grid_can_be_preflighted_without_data(tmp_path):
    from drift_aware_bgd.experiments import write_plan
    from drift_aware_bgd.plan_preflight import preflight_plan
    cfg=replace(_frozen(),output_dir=str(tmp_path/"results"))
    jobs=plan_cusum_treatments(cfg,variant="full",
            seeds=(901,),rates=(0,200),severities=("strong",))
    path=tmp_path/"policy.jsonl"
    write_plan(jobs,path)
    report=preflight_plan(path,expected_jobs=4)
    assert report["job_count"]==4
    assert report["method_counts"]=={"none":2,"proposal_selective":2}
