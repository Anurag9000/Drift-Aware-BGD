"""Scientific validation must never replace config SHA with source-count arrays."""
from dataclasses import replace
from pathlib import Path

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.analysis import DESIGN_KEYS, _design


def test_validate_run_reports_actual_stable_sha256_digest(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,
        stream=replace(cfg.stream,name="synthetic",num_domains=2,
            total_steps=8,transition_steps=2,batch_size=6,
            validation_size=0,max_eval_examples=10),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/"test_run"),
        device="cpu",checkpoint_interval=4,evaluation_interval=4)
    report=train_run(cfg)
    assert report["status"]=="completed"
    verdict=validate_run(cfg.output_dir)
    assert verdict["valid"], verdict
    assert verdict["config_digest"]==cfg.digest()
    assert isinstance(verdict["config_digest"],str)
    assert len(verdict["config_digest"])==64


def test_paired_design_keeps_independent_audit_provenance():
    assert "detector_audit_sha256" in DESIGN_KEYS
    a={"detector_audit_sha256":"a"*64}
    b={"detector_audit_sha256":"b"*64}
    assert _design(a)!=_design(b)
