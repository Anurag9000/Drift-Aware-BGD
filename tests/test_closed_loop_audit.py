"""Closed-loop VG-BGD stationary safety gates on synthetic, labeled fixtures.

These test the audit's provenance and fail-closed logic only; no real model
accuracy or real MNIST stationary feedback has been measured.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import math
import json
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.proposal_calibration import stationary_reference_protocol
from drift_aware_bgd.proposal_closed_loop import audit_closed_loop_stationarity
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM
from drift_aware_bgd.provenance import source_fingerprint

CAL={k:{"median":0.0,"mad":1.0,"scale_floor":0.01}
     for k in ("surprise","kl","conflict")}


def reference_cfg():
    base=RunConfig()
    return replace(base,
        bgd=replace(base.bgd,backend="original"),
        model=replace(base.model,source_architecture="original",
                      initialization="legacy_xavier"),
        stream=replace(base.stream,scenario="stationary",total_steps=30,
                       training_seed=9701),
        detector=replace(base.detector,mode="proposal_cusum",
                         enabled=False,warmup_steps=0),
        diffusion=replace(base.diffusion,mode="none"))


def frozen_inputs(tmp_path):
    cfg=reference_cfg()
    policy={k:getattr(cfg.detector,k) for k in
            ("cusum_weights","cusum_low","cusum_max","z_clip",
             "cusum_fast_decay","cusum_slow_decay","kl_evidence_basis",
             "warmup_steps")}
    frozen={
        "method":"proposal_cusum",
        "code_fingerprint":source_fingerprint(),
        "calibration":CAL,
        "signal_policy":policy,
        "stationary_reference_protocol":stationary_reference_protocol(cfg),
        "sources":[{"seed":9701,"training_seed":9701}],
        "threshold_calibration":{
            "calibrated":True,
            "target_false_alarms_per_1000":1.0,
            "max_stationary_active_fraction":0.05,
            "selected":{"cusum_kappa":0.35,
                        "cusum_low":1.0,"cusum_high":5.0},
            "sources":[{"seed":seed,"training_seed":seed}
                       for seed in (9703,9704,9705)],
        }}
    path=tmp_path/"frozen.json"
    path.write_text(json.dumps(frozen))
    passive={
        "method":"independent_cusum_stationary_audit",
        "passed":True,
        "code_fingerprint":source_fingerprint(),
        "frozen_calibration_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "sources":[{"seed":seed,"training_seed":seed}
                   for seed in (9706,9707)],
    }
    passive_path=tmp_path/"passive.json"
    passive_path.write_text(json.dumps(passive))
    return path, passive_path


def source_dir(tmp_path,seed,calibration_path,passive_path,
               *,alarm_permanent=False,subthreshold_diffusion=False,
               total_steps=30):
    cfg=reference_cfg()
    cfg=replace(cfg,seed=seed,
        stream=replace(cfg.stream,training_seed=seed,total_steps=total_steps),
        detector=replace(cfg.detector,enabled=True,calibration=CAL,
            calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
            audit_sha256=hashlib.sha256(passive_path.read_bytes()).hexdigest(),
            audit_empirically_passed=True,thresholds_calibrated=True),
        diffusion=replace(cfg.diffusion,mode="proposal_selective"))
    cfg.validate()
    root=tmp_path/f"active_{seed}"
    root.mkdir()
    fingerprint=source_fingerprint()
    (root/"manifest.json").write_text(json.dumps({
        "status":"completed","config":cfg.as_dict(),
        "config_digest":cfg.digest(),"code_fingerprint":fingerprint,
        "evaluation_split":"validation"}))
    (root/"summary.json").write_text(json.dumps({
        "status":"completed","completed_steps":total_steps,
        "code_fingerprint":fingerprint}))
    maximum_q=cfg.bgd.std_init**2*min(
        cfg.diffusion.strength,cfg.diffusion.max_added_variance_ratio)
    detector=ThreeSignalCUSUM(cfg.detector)
    # This synthetic fixture emits ACTUAL causal CUSUM values, rather than
    # inventing self-consistent looking alarm/volatility pairs.
    stationary_nll = 0.0
    # CUSUM target S=1.8 -> volatility=(1.8-1.0)/4=0.2.
    # For a one-step entry, evidence must be S+kappa=2.15, followed by
    # constant evidence=kappa=.35 to maintain S without crossing an alarm.
    robust_scale=1.4826*CAL["surprise"]["mad"]
    z_entry=(1.8+cfg.detector.cusum_kappa)/cfg.detector.cusum_weights[0]
    z_maintain=cfg.detector.cusum_kappa/cfg.detector.cusum_weights[0]
    with (root/"prequential.jsonl").open("w") as file:
        for step in range(1,total_steps+1):
            if alarm_permanent:
                surprise=100.0
            elif subthreshold_diffusion:
                surprise=robust_scale*(z_entry if step == 1 else z_maintain)
            else:
                surprise=stationary_nll
            observed=detector.observe(surprise)
            fraction=(0.5 if alarm_permanent else
                      0.2 if subthreshold_diffusion else 0.0)
            q=maximum_q*min(fraction,observed.volatility)
            # The source's mean_gate is the average posterior-variance ratio
            # after lower/upper gating. In this uncapped fixture, the exact
            # identity is Q = sigma0² * alpha * V * mean_gate.
            mean_gate=(q/(maximum_q*observed.volatility)
                       if observed.volatility else 0.0)
            file.write(json.dumps({
                "step":step,"prequential_nll":surprise,
                "lagged_posterior_kl":None,
                "lagged_gradient_conflict":None,
                "alarm":observed.alarm,
                "alarm_active":observed.active,
                "volatility":observed.volatility,
                "applied_volatility":observed.volatility,
                "added_variance_mean":q,
                "mean_gate":mean_gate})+"\n")
    return str(root)


def audit(tmp_path, runs, *, min_steps=50):
    cal, passive=frozen_inputs(tmp_path)
    return audit_closed_loop_stationarity(
        str(cal),str(passive),runs,str(tmp_path/"audit.json"),
        min_runs=2,min_steps=min_steps,max_normalized_q=0.05)


def test_fully_quiet_closed_loop_audit_passes(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=source_dir(tmp_path,9720,frozen,passive)
    b=source_dir(tmp_path,9721,frozen,passive)
    result=audit_closed_loop_stationarity(
        str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
        min_runs=2,min_steps=50)
    assert result["passed"]
    assert result["alarms"]==0 and result["stationary_active_fraction"]==0
    assert result["normalized_mean_Q"]==0.0
    assert result["eligible_steps"]==60
    assert len(result["sources"])==2
    assert Path(tmp_path/"result.json").exists()
    with pytest.raises(FileExistsError):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
            min_runs=2,min_steps=50)


def test_single_rare_alarm_fails_occupancy_even_if_event_rate_passes(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=source_dir(tmp_path,9720,frozen,passive,
                 alarm_permanent=True,total_steps=1200)
    b=source_dir(tmp_path,9721,frozen,passive,total_steps=1200)
    result=audit_closed_loop_stationarity(
        str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
        min_runs=2,min_steps=2000)
    assert result["alarms"]==1
    assert result["empirical_alarms_per_1000"]==pytest.approx(1000/2400)
    assert result["empirical_alarms_per_1000"]<=result["target_alarms_per_1000"]
    assert result["stationary_active_fraction"]==0.5
    assert not result["passed"]


def test_subthreshold_variance_diffusion_fails_without_any_alarms(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=source_dir(tmp_path,9720,frozen,passive,
                 subthreshold_diffusion=True)
    b=source_dir(tmp_path,9721,frozen,passive,
                 subthreshold_diffusion=True)
    result=audit_closed_loop_stationarity(
        str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
        min_runs=2,min_steps=50)
    assert result["alarms"]==0
    assert result["stationary_active_fraction"]==0.0
    assert result["normalized_mean_Q"]==pytest.approx(0.2)
    assert not result["passed"]


def test_cannot_reuse_passive_or_scientific_seed(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=source_dir(tmp_path,9706,frozen,passive)
    b=source_dir(tmp_path,9721,frozen,passive)
    with pytest.raises(ValueError,match="reused"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
            min_runs=2,min_steps=50)


def test_cannot_change_original_bgd_source_hyperparameter(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive))
    b=source_dir(tmp_path,9721,frozen,passive)
    manifest_path=a/"manifest.json"
    data=json.loads(manifest_path.read_text())
    data["config"]["bgd"]["std_init"]=0.08
    data["config_digest"]=RunConfig.from_dict(data["config"]).digest()
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="stationary model/data protocol"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],str(tmp_path/"result.json"),
            min_runs=2,min_steps=50)


def test_failed_passive_audit_cannot_be_laundered(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=source_dir(tmp_path,9720,frozen,passive)
    b=source_dir(tmp_path,9721,frozen,passive)
    proof=json.loads(passive.read_text())
    proof["passed"]=False
    passive.write_text(json.dumps(proof))
    with pytest.raises(ValueError,match="matching PASSED passive audit"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[a,b],str(tmp_path/"result.json"),
            min_runs=2,min_steps=50)


def test_trace_corruption_is_rejected(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive))
    b=source_dir(tmp_path,9721,frozen,passive)
    path=a/"prequential.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows[8]["alarm_active"]=True
    path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    with pytest.raises(ValueError,match="event versus active-state"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],str(tmp_path/"result.json"),
            min_runs=2,min_steps=50)



def test_independent_replay_rejects_self_consistent_fake_alarm_trace(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive))
    b=source_dir(tmp_path,9721,frozen,passive)
    path=a/"prequential.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    # Event and active flags are still plausible, but the CUSUM score is
    # not the one implied by the source's actual causal evidence.
    rows[8]["volatility"]=0.3
    rows[8]["applied_volatility"]=0.3
    path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    with pytest.raises(ValueError,match="detector replay"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],
            str(tmp_path/"result.json"),min_runs=2,min_steps=50)


def test_zero_volatility_cannot_inject_process_variance(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive))
    b=source_dir(tmp_path,9721,frozen,passive)
    path=a/"prequential.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    # Small enough to fit global Q cap, but impossible with V_t=0.
    rows[12]["added_variance_mean"]=1e-9
    path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    with pytest.raises(ValueError,match="causal volatility-scaled bound"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],
            str(tmp_path/"result.json"),min_runs=2,min_steps=50)



def test_nonzero_volatility_cannot_hide_missing_diffusion(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive,
                      subthreshold_diffusion=True))
    b=source_dir(tmp_path,9721,frozen,passive,
                 subthreshold_diffusion=True)
    path=a/"prequential.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    # The detector is active at a sub-alarm V=.2 with nonzero min_gate.
    # Replacing actual Q with zero makes a broken no-op adaptation look safe.
    rows[12]["added_variance_mean"]=0.0
    path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    with pytest.raises(ValueError,match="below the selective gate floor"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],
            str(tmp_path/"result.json"),min_runs=2,min_steps=50)


def test_mean_gate_cannot_disagree_with_source_injected_variance(tmp_path):
    frozen,passive=frozen_inputs(tmp_path)
    a=Path(source_dir(tmp_path,9720,frozen,passive,
                      subthreshold_diffusion=True))
    b=source_dir(tmp_path,9721,frozen,passive,
                 subthreshold_diffusion=True)
    path=a/"prequential.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows[12]["mean_gate"]=0.6
    path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    with pytest.raises(ValueError,match="inconsistent with the reported"):
        audit_closed_loop_stationarity(
            str(frozen),str(passive),[str(a),b],
            str(tmp_path/"result.json"),min_runs=2,min_steps=50)
