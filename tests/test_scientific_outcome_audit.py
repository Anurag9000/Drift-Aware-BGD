"""Recompute all evaluator-only research outcomes and latent rate truth."""
import json
from dataclasses import replace
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def _run(tmp_path):
    base=RunConfig()
    cfg=replace(base,stream=replace(base.stream,name="synthetic",
                num_domains=2,total_steps=8,transition_steps=2,batch_size=8,
                validation_size=0,max_eval_examples=12),
                bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
                detector=replace(base.detector,warmup_steps=2),
                output_dir=str(tmp_path/"run"),device="cpu",
                evaluation_interval=4,checkpoint_interval=4)
    train_run(cfg,download=False)
    assert validate_run(cfg.output_dir)["valid"]
    return cfg


def test_corrupted_hidden_truth_rate_rejected(tmp_path):
    cfg=_run(tmp_path)
    path=tmp_path/"run"/"environment_truth.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rows[2]["true_drift_rate_proxy"]=0.987654321
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("drift rate mismatch" in x for x in report["problems"])


def test_changed_rate_tracking_summary_rejected(tmp_path):
    cfg=_run(tmp_path)
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["rate_tracking"]["true_rate_proxy_mean"]=987
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("rate_tracking" in x for x in report["problems"])


def test_changed_detection_summary_rejected(tmp_path):
    cfg=_run(tmp_path)
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["detection"]["false_alarms"]=123
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("detection" in x for x in report["problems"])


def test_changed_recurrence_summary_rejected(tmp_path):
    cfg=_run(tmp_path)
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["recurrence"]=[]
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("recurrence" in x for x in report["problems"])
