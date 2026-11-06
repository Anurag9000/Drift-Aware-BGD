from dataclasses import replace
import json
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.provenance import source_fingerprint
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run

def test_fingerprint_is_content_based_and_path_independent(tmp_path):
    one=tmp_path/"a"
    two=tmp_path/"b"
    one.mkdir()
    two.mkdir()
    (one/"example.py").write_text("x=1\n")
    (two/"example.py").write_text("x=1\n")
    assert source_fingerprint(one)==source_fingerprint(two)
    (two/"example.py").write_text("x=2\n")
    assert source_fingerprint(one)!=source_fingerprint(two)

def test_resuming_different_source_is_rejected(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,name="synthetic",num_domains=2,
        total_steps=8,transition_steps=2,batch_size=6,validation_size=0,
        max_eval_examples=10),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/"run"),device="cpu",
        checkpoint_interval=4,evaluation_interval=4)
    train_run(cfg,stop_after=4)
    manifest_path=tmp_path/"run"/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    assert manifest["code_fingerprint"]==source_fingerprint()
    manifest["code_fingerprint"]="0"*64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="Source code changed"):
        train_run(cfg,resume=True)

def test_scientific_audit_detects_fingerprint_mismatch(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,name="synthetic",num_domains=2,
        total_steps=8,transition_steps=2,batch_size=6,validation_size=0,
        max_eval_examples=10),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        output_dir=str(tmp_path/"completed"),device="cpu",
        checkpoint_interval=4,evaluation_interval=4)
    train_run(cfg)
    assert validate_run(cfg.output_dir)["valid"]
    manifest_path=tmp_path/"completed"/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    manifest["code_fingerprint"]="f"*64
    manifest_path.write_text(json.dumps(manifest))
    assert not validate_run(cfg.output_dir)["valid"]
