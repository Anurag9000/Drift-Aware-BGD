"""Scientific artifact validation: reject incomplete or tampered evaluation data."""
import json
from dataclasses import replace
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def _sample_run(tmp_path):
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


def test_tampered_summary_is_not_valid(tmp_path):
    cfg=_sample_run(tmp_path)
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["mean_prequential_nll"]+=.25
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("summary disagrees" in v for v in report["problems"])


def test_corrupt_ece_is_not_valid(tmp_path):
    cfg=_sample_run(tmp_path)
    path=tmp_path/"run"/"evaluations.jsonl"
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[-1]["eces"][0]=float("nan")
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("Invalid per-domain eces" in v for v in report["problems"])


def test_corrupt_final_seen_domain_accuracy_is_not_valid(tmp_path):
    cfg=_sample_run(tmp_path)
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["retention"]["final_mean_accuracy"]+=.2
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("retention summary disagrees" in v for v in report["problems"])
