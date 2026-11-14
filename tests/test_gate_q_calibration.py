"""Gate allocation should be compared at validated, independently matched Q."""
from dataclasses import replace
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import gate_q_calibration as gq


def _frozen_config():
    cfg=RunConfig()
    cal={name:{"median":0.,"mad":1.,"scale_floor":1e-6}
         for name in ("surprise","kl","conflict")}
    return replace(cfg,model=replace(cfg.model,
        source_architecture="original",initialization="legacy_xavier"),
        bgd=replace(cfg.bgd,backend="original"),
        detector=replace(cfg.detector,mode="proposal_cusum",
            enabled=True,calibration=cal,calibration_sha256="a"*64,
            audit_empirically_passed=True,audit_sha256="b"*64,
            closed_loop_empirically_passed=True,
            closed_loop_audit_sha256="c"*64))


def test_fit_and_audit_manifests_reserve_disjoint_sources():
    cfg=_frozen_config()
    fit=gq.plan_gate_budget_sources(cfg,role="gate_budget_fit",
        methods=("proposal_global",),strengths=(.0005,.001))
    audit=gq.plan_gate_budget_sources(cfg,role="gate_budget_audit",
        methods=("proposal_global",),strengths=(.0005,.001))
    assert len(fit)==9
    assert len(audit)==6
    assert {x.seed for x in fit}=={9740,9741,9742}
    assert {x.seed for x in audit}=={9750,9751}
    assert all(x.stream.training_seed==x.seed for x in fit+audit)
    assert len({x.digest() for x in fit+audit})==15
    assert {x.diffusion.mode for x in fit}=={
        "proposal_selective","proposal_global"}


def _evidence(seed,mode,strength,q):
    return {
        "path":f"/unexecuted/seed_{seed}_{mode}_{strength}",
        "seed":seed,"mode":mode,"strength":strength,
        "paired_identity":f"paired-seed-{seed}",
        "population_protocol":gq._population_protocol(_frozen_config()),
        "dataset_fingerprints":{"train":"x"*64,
                                "validation":"y"*64,
                                "test":"z"*64},
        "total_steps":3000,
        "source_fingerprint":"f"*64,
        "trace_sha256":"t"*64,
        "manifest_sha256":"m"*64,
        "run_digest":"r"*64,
        "cumulative_mean_q":q,
        "mean_q":q/3000,
    }


def _mocked_sources(monkeypatch, *, audit_worsens=False):
    def fake(dirs,*,role):
        seeds=(9740,9741,9742) if role=="gate_budget_fit" else (9750,9751)
        if dirs==["reference"]:
            return [_evidence(seed,"proposal_selective",.001,1.0)
                    for seed in seeds]
        assert dirs==["candidate"]
        q=(1.50 if audit_worsens and role=="gate_budget_audit" else 1.02)
        return ([_evidence(seed,"proposal_global",.0005,.50)
                for seed in seeds] if role=="gate_budget_fit" else []) + [
                   _evidence(seed,"proposal_global",.001,q)
                   for seed in seeds]
    monkeypatch.setattr(gq,"_read_collection",fake)
    monkeypatch.setattr(gq,"source_fingerprint",lambda:"f"*64)


def test_match_strength_uses_paired_seed_budgets_not_raw_strength(tmp_path,monkeypatch):
    _mocked_sources(monkeypatch)
    document=gq.freeze_gate_budget(["reference"],["candidate"],
        str(tmp_path/"frozen.json"),methods=("proposal_global",),
        strengths=(.0005,.001),minimum_steps=6000)
    selected=document["selected_strengths"]["proposal_global"]
    assert selected["strength"]==.001
    assert selected["mean_relative_gap"]==pytest.approx(.02)
    assert document["status"]=="validation_selected_not_yet_independently_audited"
    audit=gq.audit_gate_budget(str(tmp_path/"frozen.json"),
        ["reference"],["candidate"],str(tmp_path/"audit.json"))
    assert audit["independent_audit_passed"]
    assert audit["audit_seeds"]==[9750,9751]


def test_independent_audit_can_fail_without_retuning(tmp_path,monkeypatch):
    _mocked_sources(monkeypatch)
    gq.freeze_gate_budget(["reference"],["candidate"],
        str(tmp_path/"frozen.json"),methods=("proposal_global",),
        strengths=(.0005,.001))
    _mocked_sources(monkeypatch,audit_worsens=True)
    with pytest.raises(ValueError,match="failed frozen"):
        gq.audit_gate_budget(str(tmp_path/"frozen.json"),
            ["reference"],["candidate"],str(tmp_path/"audit_failed.json"))
    report=json.loads((tmp_path/"audit_failed.json").read_text())
    assert not report["independent_audit_passed"]


def test_missing_strength_or_seed_coverage_refused():
    refs=[_evidence(seed,"proposal_selective",.001,1.)
          for seed in (9740,9741,9742)]
    cands=[_evidence(seed,"proposal_global",.001,1.)
           for seed in (9740,9741)]
    with pytest.raises(ValueError,match="Missing complete"):
        gq._match_cells(refs,cands,methods=("proposal_global",),
                        strengths=(.001,),minimum_seeds=3,
                        minimum_steps=6000)


def test_reference_with_no_injection_cannot_match_zero_budget():
    refs=[_evidence(seed,"proposal_selective",.001,0.)
          for seed in (9740,9741,9742)]
    cands=[_evidence(seed,"proposal_global",.001,0.)
           for seed in (9740,9741,9742)]
    with pytest.raises(ValueError,match="zero/nonfinite"):
        gq._match_cells(refs,cands,methods=("proposal_global",),
                        strengths=(.001,),minimum_seeds=3,
                        minimum_steps=6000)


def test_fit_fails_closed_on_invalid_role_or_duplicate_seed():
    cfg=_frozen_config()
    with pytest.raises(ValueError):
        gq.plan_gate_budget_sources(cfg,role="confirmatory")
    with pytest.raises(ValueError):
        gq.plan_gate_budget_sources(cfg,role="gate_budget_fit",seeds=(9740,9740))
    with pytest.raises(ValueError,match="reserved"):
        gq.plan_gate_budget_sources(cfg,role="gate_budget_fit",seeds=(41,))


def test_selected_audit_planner_uses_only_frozen_strengths(tmp_path,monkeypatch):
    _mocked_sources(monkeypatch)
    cfg=_frozen_config()
    # The source-fitting mock is a different exact source environment.
    frozen=gq.freeze_gate_budget(["reference"],["candidate"],
        str(tmp_path/"frozen.json"),methods=("proposal_global",),
        strengths=(.0005,.001))
    jobs=gq.plan_frozen_gate_budget_audit(
        cfg,frozen_calibration=str(tmp_path/"frozen.json"))
    assert len(jobs)==4
    assert {j.seed for j in jobs}=={9750,9751}
    assert {j.diffusion.mode for j in jobs}=={
        "proposal_selective","proposal_global"}
    assert all(j.diffusion.strength==.001 for j in jobs)
    assert all(j.stream.training_seed==j.seed for j in jobs)


def test_matched_gate_treatment_planner_requires_independent_pass_and_pairs_seeds(
        tmp_path,monkeypatch):
    from drift_aware_bgd.comparison_protocol import comparison_protocol_sha256
    from drift_aware_bgd.experiments import write_plan
    from drift_aware_bgd.suite_audit import audit_suite
    _mocked_sources(monkeypatch)
    base=_frozen_config()
    fit_file=str(tmp_path/"frozen.json")
    audit_file=str(tmp_path/"audit.json")
    gq.freeze_gate_budget(["reference"],["candidate"],fit_file,
        methods=("proposal_global",),strengths=(.0005,.001))
    gq.audit_gate_budget(fit_file,["reference"],["candidate"],audit_file)
    jobs=gq.plan_frozen_gate_q_treatments(
        base,calibration=fit_file,audit=audit_file,seeds=(901,902))
    assert len(jobs)==6
    assert {j.diffusion.mode for j in jobs}=={
        "none","proposal_selective","proposal_global"}
    assert len({comparison_protocol_sha256(j) for j in jobs})==1
    assert all(j.diffusion.matched_q_audit_sha256 for j in jobs)
    assert all(gq.verify_gate_q_evidence(j)["audit_passed"] for j in jobs)
    plan=tmp_path/"matched_plan.jsonl"
    write_plan(jobs,plan)
    audit=audit_suite(
        plan,required_methods=("none","proposal_selective","proposal_global"),
        method_dimension="matched_q",check_results=False,
        expected_total_jobs=6,expected_pairing_strata=2)
    assert audit["complete"]


def test_match_q_proof_tampering_and_unselected_strength_rejected(tmp_path,monkeypatch):
    _mocked_sources(monkeypatch)
    base=_frozen_config()
    fit_file=str(tmp_path/"frozen.json")
    audit_file=str(tmp_path/"audit.json")
    gq.freeze_gate_budget(["reference"],["candidate"],fit_file,
        methods=("proposal_global",),strengths=(.0005,.001))
    gq.audit_gate_budget(fit_file,["reference"],["candidate"],audit_file)
    jobs=gq.plan_frozen_gate_q_treatments(
        base,calibration=fit_file,audit=audit_file,seeds=(901,))
    global_job=next(job for job in jobs
                    if job.diffusion.mode=="proposal_global")
    bad=replace(global_job,diffusion=replace(global_job.diffusion,
                                            strength=.0005))
    with pytest.raises(ValueError,match="strength diverges"):
        gq.verify_gate_q_evidence(bad)
    with open(audit_file,"a") as file:
        file.write(" ")
    with pytest.raises(ValueError,match="contents have changed"):
        gq.verify_gate_q_evidence(global_job)
