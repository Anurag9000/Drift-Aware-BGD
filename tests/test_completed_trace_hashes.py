"""Independent summary checks bind complete JSONL trace bytes."""
from dataclasses import replace
import json
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def test_complete_traces_are_attested_and_tampering_is_rejected(tmp_path):
    cfg=RunConfig()
    cfg=replace(cfg,stream=replace(cfg.stream,name="synthetic",
        num_domains=2,batch_size=4,total_steps=6,transition_steps=2,
        validation_size=0,max_eval_examples=20),
        bgd=replace(cfg.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(cfg.detector,warmup_steps=2),
        device="cpu",output_dir=str(tmp_path/"run"),
        evaluation_interval=3,checkpoint_interval=3)
    train_run(cfg)
    assert validate_run(cfg.output_dir)["valid"]
    manifest=json.loads((tmp_path/"run"/"manifest.json").read_text())
    summary=json.loads((tmp_path/"run"/"summary.json").read_text())
    assert manifest["completed_trace_hashes"]==summary["completed_trace_hashes"]
    record=tmp_path/"run"/"prequential.jsonl"
    text=record.read_text()
    record.write_text(text+"\n")
    audit=validate_run(cfg.output_dir)
    assert not audit["valid"]
    assert any("SHA256" in message for message in audit["problems"])
