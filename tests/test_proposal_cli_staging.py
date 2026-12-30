"""Regression tests for real CLI staging and frozen proposal activation."""
from argparse import Namespace
from pathlib import Path
import hashlib
import json
import pytest
from drift_aware_bgd.cli import _base_config
from drift_aware_bgd.provenance import source_fingerprint

CAL = {signal: {"median": 0.0, "mad": 1.0, "scale_floor": 0.01}
       for signal in ("surprise", "kl", "conflict")}


def frozen_cusum(path: Path) -> Path:
    policy = {
        "cusum_weights": [0.5, 0.25, 0.25],
        "cusum_low": 1.0,
        "cusum_max": 100.0,
        "z_clip": 10.0,
        "cusum_fast_decay": 0.7,
        "cusum_slow_decay": 0.98,
        "kl_evidence_basis": "total",
    }
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.proposal_calibration import stationary_reference_protocol
    source_cfg = RunConfig.load(
        Path(__file__).resolve().parents[1]/"configs"/
        "proposal_stationary_calibration.json")
    payload = {
        "stationary_reference_protocol":stationary_reference_protocol(source_cfg),
        "method": "proposal_cusum",
        "calibration": CAL,
        "code_fingerprint": source_fingerprint(),
        "signal_policy": policy,
        "threshold_calibration": {
            "calibrated": True,
            "selected": {
                "cusum_kappa": 0.35,
                "cusum_low": 1.0,
                "cusum_high": 5.0,
            },
            "stationary_holdout_run_count": 3,
            "stationary_holdout_total_steps": 3000,
        },
    }
    path.write_text(json.dumps(payload))
    return path


def cli_args(config: Path, **kwargs) -> Namespace:
    return Namespace(config=str(config), **kwargs)


def test_staged_budget_run_parses_then_activates_proposal(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = root/"configs"/"proposal_budget_validation.json"
    frozen = frozen_cusum(tmp_path/"cusum.json")
    cfg = _base_config(cli_args(
        config, method="proposal_selective",
        cusum_calibration=str(frozen), device="cpu",
        output=str(tmp_path/"validation_run"),
    ))
    assert cfg.bgd.backend == "original"
    assert cfg.detector.mode == "proposal_cusum"
    assert cfg.detector.enabled
    assert cfg.detector.thresholds_calibrated
    assert cfg.detector.threshold_holdout_runs == 3
    assert cfg.detector.threshold_holdout_steps == 3000
    assert cfg.detector.calibration_sha256 == hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert cfg.diffusion.mode == "proposal_selective"
    cfg.validate()


def test_staging_config_by_itself_is_valid():
    config = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    cfg = _base_config(cli_args(config))
    assert not cfg.detector.enabled
    assert cfg.diffusion.mode == "none"


def test_cusum_rejects_mismatched_source_revision(tmp_path):
    config = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    frozen = frozen_cusum(tmp_path/"cusum.json")
    data = json.loads(frozen.read_text())
    data["code_fingerprint"] = "0"*64
    frozen.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different code revision"):
        _base_config(cli_args(
            config, method="proposal_selective",
            cusum_calibration=str(frozen)))


def test_selective_diffusion_without_calibration_fails():
    config = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    with pytest.raises(ValueError, match="Gated adaptation"):
        _base_config(cli_args(config, method="proposal_selective"))



def test_audit_binding_requires_matching_frozen_calibration(tmp_path):
    cfg_path=Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    frozen=frozen_cusum(tmp_path/"frozen.json")
    audit=tmp_path/"audit.json"
    proof={
        "method":"independent_cusum_stationary_audit",
        "passed":True,
        "code_fingerprint":source_fingerprint(),
        "frozen_calibration_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "audited_run_count":2,"steps":2000,
    }
    audit.write_text(json.dumps(proof))
    job=_base_config(cli_args(cfg_path,method="proposal_selective",
                cusum_calibration=str(frozen),cusum_audit=str(audit)))
    assert job.detector.audit_empirically_passed
    assert job.detector.audit_sha256==hashlib.sha256(audit.read_bytes()).hexdigest()
    proof["frozen_calibration_sha256"]="f"*64
    audit.write_text(json.dumps(proof))
    with pytest.raises(ValueError,match="does not match calibration"):
        _base_config(cli_args(cfg_path,method="proposal_selective",
                    cusum_calibration=str(frozen),cusum_audit=str(audit)))


def test_failed_or_insufficient_cusum_audit_blocks_cli(tmp_path):
    cfg_path=Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    frozen=frozen_cusum(tmp_path/"frozen.json")
    audit=tmp_path/"audit.json"
    proof={
        "method":"independent_cusum_stationary_audit",
        "passed":False,
        "code_fingerprint":source_fingerprint(),
        "frozen_calibration_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "audited_run_count":2,"steps":2000,
    }
    audit.write_text(json.dumps(proof))
    with pytest.raises(ValueError,match="audit failed"):
        _base_config(cli_args(cfg_path,method="proposal_selective",
                    cusum_calibration=str(frozen),cusum_audit=str(audit)))
    proof["passed"]=True
    proof["steps"]=1000
    audit.write_text(json.dumps(proof))
    with pytest.raises(ValueError,match="insufficient evidence"):
        _base_config(cli_args(cfg_path,method="proposal_selective",
                    cusum_calibration=str(frozen),cusum_audit=str(audit)))



def test_frozen_cusum_refuses_changed_batch_size_or_architecture(tmp_path):
    config = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    frozen = frozen_cusum(tmp_path/"cusum.json")
    with pytest.raises(ValueError, match="source stream protocol mismatch: batch_size"):
        _base_config(cli_args(config,method="proposal_selective",
            cusum_calibration=str(frozen),batch_size=32))
    data=json.loads(frozen.read_text())
    data["stationary_reference_protocol"]["model"]["hidden_dim"]=128
    frozen.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="source model/BGD protocol mismatch"):
        _base_config(cli_args(config,method="proposal_selective",
            cusum_calibration=str(frozen)))



def test_cli_binds_closed_loop_proof_and_rejects_tampering(tmp_path):
    cfg_path=Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    frozen=frozen_cusum(tmp_path/"cusum.json")
    passive=tmp_path/"passive.json"
    passive.write_text(json.dumps({
        "method":"independent_cusum_stationary_audit",
        "passed":True,"code_fingerprint":source_fingerprint(),
        "frozen_calibration_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "audited_run_count":2,"steps":2000}))
    loop=tmp_path/"closed_loop.json"
    payload={
        "method":"closed_loop_stationary_vg_bgd_audit",
        "passed":True,"code_fingerprint":source_fingerprint(),
        "frozen_calibration_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "passive_audit_sha256":hashlib.sha256(passive.read_bytes()).hexdigest(),
        "audited_run_count":2,"total_steps":2000,"eligible_steps":1600,
    }
    loop.write_text(json.dumps(payload))
    kwargs=dict(method="proposal_selective",
                cusum_calibration=str(frozen),cusum_audit=str(passive),
                closed_loop_audit=str(loop))
    activated=_base_config(cli_args(cfg_path,**kwargs))
    assert activated.detector.closed_loop_empirically_passed
    assert activated.detector.closed_loop_audit_sha256==hashlib.sha256(loop.read_bytes()).hexdigest()
    payload["passive_audit_sha256"]="f"*64
    loop.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match="does not match frozen detector evidence"):
        _base_config(cli_args(cfg_path,**kwargs))
    payload["passive_audit_sha256"]=hashlib.sha256(passive.read_bytes()).hexdigest()
    payload["passed"]=False
    loop.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match="feedback audit failed"):
        _base_config(cli_args(cfg_path,**kwargs))


@pytest.mark.parametrize("field,value", [("cusum_leak", 0.95),
                                         ("cusum_anti_windup", True)])
def test_cusum_rejects_changed_accumulator_policy(tmp_path, field, value):
    source = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    data = json.loads(source.read_text())
    data.setdefault("detector", {})[field] = value
    config = tmp_path/"config.json"
    config.write_text(json.dumps(data))
    frozen = frozen_cusum(tmp_path/"cusum.json")
    with pytest.raises(ValueError, match="signal policy mismatch"):
        _base_config(cli_args(config, method="proposal_selective",
                              cusum_calibration=str(frozen)))
