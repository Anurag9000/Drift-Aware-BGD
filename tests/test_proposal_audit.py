"""No-retuning CUSUM audit: source binding, disjoint seeds, empirical fail-closed.

Fake manifests/traces exercise the pure audit logic, not benchmark outcomes.
"""
from pathlib import Path
from dataclasses import replace
import hashlib
import json

import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.proposal_audit import audit_frozen_cusum
from drift_aware_bgd.provenance import source_fingerprint


CAL = {k:{"median":0.0,"mad":1.0,"scale_floor":0.01}
       for k in ("surprise","kl","conflict")}


def frozen_document(root):
    cfg = RunConfig()
    from drift_aware_bgd.proposal_calibration import stationary_reference_protocol
    from dataclasses import replace
    cfg = replace(cfg,
        model=replace(cfg.model, source_architecture="original",
                      initialization="legacy_xavier"),
        bgd=replace(cfg.bgd, backend="original"),
        stream=replace(cfg.stream, scenario="stationary"),
        detector=replace(cfg.detector, mode="proposal_cusum",
                         enabled=False, warmup_steps=0))
    policy = {k:getattr(cfg.detector,k) for k in (
        "cusum_weights","cusum_low","cusum_max","z_clip",
        "cusum_fast_decay","cusum_slow_decay","kl_evidence_basis",
        "warmup_steps")}
    frozen = {
        "method":"proposal_cusum","code_fingerprint":source_fingerprint(),
        "stationary_reference_protocol":stationary_reference_protocol(cfg),
        "signal_policy":policy,"calibration":CAL,
        "sources":[{"seed":9701,"training_seed":9701}],
        "threshold_calibration":{
            "calibrated":True, "stationary_holdout_run_count":3,
            "stationary_holdout_total_steps":3000,
            "target_false_alarms_per_1000":1.0,
            "max_stationary_active_fraction":0.05,
            "selected":{"cusum_kappa":0.35,"cusum_low":1.0,"cusum_high":5.0},
            "sources":[{"seed":s,"training_seed":s} for s in (9703,9704,9705)],
        },
    }
    path=root/"cusum.json"
    path.write_text(json.dumps(frozen))
    return path


def make_source(root,seed,*,surprise=0.0,total_steps=25):
    cfg=RunConfig()
    cfg=replace(cfg,seed=seed,
        model=replace(cfg.model,source_architecture="original",
                      initialization="legacy_xavier"),
        bgd=replace(cfg.bgd,backend="original"),
        stream=replace(cfg.stream,scenario="stationary",
            total_steps=total_steps,training_seed=seed),
        detector=replace(cfg.detector,mode="proposal_cusum",enabled=False,
                         warmup_steps=0),
        diffusion=replace(cfg.diffusion,mode="none"))
    cfg.validate()
    path=root/f"stationary_{seed}"
    path.mkdir()
    fingerprint=source_fingerprint()
    (path/"manifest.json").write_text(json.dumps({
        "status":"completed","config":cfg.as_dict(),
        "config_digest":cfg.digest(),
        "evaluation_split":"validation",
        "code_fingerprint":fingerprint,
    }))
    (path/"summary.json").write_text(json.dumps({
        "status":"completed","completed_steps":total_steps,
        "code_fingerprint":fingerprint,
    }))
    with (path/"prequential.jsonl").open("w") as handle:
        for step in range(1,total_steps+1):
            handle.write(json.dumps({
                "step":step, "prequential_nll":surprise,
                "lagged_posterior_kl":0.0,
                "lagged_gradient_conflict":0.0,
            })+"\n")
    return str(path)


def test_disjoint_stationary_audit_passes_without_refitting(tmp_path):
    frozen=frozen_document(tmp_path)
    one=make_source(tmp_path,9706)
    two=make_source(tmp_path,9707)
    target=tmp_path/"audit.json"
    result=audit_frozen_cusum(str(frozen),[one,two],str(target),
                              min_runs=2,min_steps=40)
    assert result["passed"]
    assert result["audited_run_count"]==2
    assert result["steps"]==50
    assert result["alarms"]==0
    assert result["frozen_calibration_sha256"]==hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert target.exists()
    assert "population" in result["claim_scope"]


def test_audit_does_not_retune_thresholds_when_alarm_limit_fails(tmp_path):
    frozen=frozen_document(tmp_path)
    one=make_source(tmp_path,9706,surprise=100.0)
    two=make_source(tmp_path,9707,surprise=100.0)
    target=tmp_path/"failed_audit.json"
    result=audit_frozen_cusum(str(frozen),[one,two],str(target),
                              min_runs=2,min_steps=40)
    assert not result["passed"]
    assert result["alarms"]>0
    assert json.loads(target.read_text())["passed"] is False
    assert json.loads(frozen.read_text())["threshold_calibration"]["selected"]["cusum_high"]==5.0


def test_audit_rejects_training_seed_overlap_with_fitting_sources(tmp_path):
    frozen=frozen_document(tmp_path)
    source=make_source(tmp_path,9703)
    other=make_source(tmp_path,9707)
    with pytest.raises(ValueError,match="reserved|shares frozen"):
        audit_frozen_cusum(str(frozen),[source,other],
                           str(tmp_path/"audit.json"),min_runs=2,min_steps=40)


def test_audit_rejects_reused_reference_twice(tmp_path):
    frozen=frozen_document(tmp_path)
    source=make_source(tmp_path,9706)
    with pytest.raises(ValueError,match="Repeated"):
        audit_frozen_cusum(str(frozen),[source,source],
                           str(tmp_path/"audit.json"),min_runs=2,min_steps=40)


def test_audit_rejects_tampered_digest(tmp_path):
    frozen=frozen_document(tmp_path)
    source=Path(make_source(tmp_path,9706))
    other=make_source(tmp_path,9707)
    manifest_path=source/"manifest.json"
    bad=json.loads(manifest_path.read_text())
    bad["config_digest"]="invalid"
    manifest_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match="digest mismatch"):
        audit_frozen_cusum(str(frozen),[str(source),other],
                           str(tmp_path/"audit.json"),min_runs=2,min_steps=40)


def test_audit_document_is_immutable(tmp_path):
    frozen=frozen_document(tmp_path)
    a=make_source(tmp_path,9706)
    b=make_source(tmp_path,9707)
    dest=tmp_path/"audit.json"
    audit_frozen_cusum(str(frozen),[a,b],str(dest),
                       min_runs=2,min_steps=40)
    with pytest.raises(FileExistsError):
        audit_frozen_cusum(str(frozen),[a,b],str(dest),
                           min_runs=2,min_steps=40)



def test_independent_audit_rejects_saturated_false_activation(tmp_path):
    frozen=frozen_document(tmp_path)
    a=make_source(tmp_path,9706,surprise=20.0,total_steps=1000)
    b=make_source(tmp_path,9707,surprise=20.0,total_steps=1000)
    report=audit_frozen_cusum(str(frozen),[a,b],
        str(tmp_path/"audit.json"),min_runs=2,min_steps=2000)
    assert report["alarms"]==2
    # At 1 alarm per 1000, the event-rate constraint alone would pass.
    assert report["empirical_false_alarms_per_1000"] == 1.0
    assert report["stationary_active_fraction"] > 0.95
    assert not report["passed"]



def test_stationary_audit_rejects_different_model_hyperparameters(tmp_path):
    frozen=frozen_document(tmp_path)
    source=Path(make_source(tmp_path,9706))
    second=make_source(tmp_path,9707)
    manifest_path=source/"manifest.json"
    from drift_aware_bgd.config import RunConfig
    m=json.loads(manifest_path.read_text())
    m["config"]["bgd"]["std_init"]=0.17
    parsed=RunConfig.from_dict(m["config"])
    m["config_digest"]=parsed.digest()
    manifest_path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="source protocol"):
        audit_frozen_cusum(str(frozen),[str(source),second],
            str(tmp_path/"audit.json"),min_runs=2,min_steps=40)
