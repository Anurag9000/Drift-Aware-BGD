"""Proper multiclass held-out Brier evaluation and scientific audit."""
import json
from dataclasses import replace

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run


def cfg(tmp_path):
    base=RunConfig()
    return replace(
        base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
                       total_steps=8,batch_size=8,transition_steps=2,
                       max_eval_examples=12,validation_size=0),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        output_dir=str(tmp_path/"test"),device="cpu",
        evaluation_interval=4,checkpoint_interval=4)


def test_multiclass_brier_present_and_reproducible(tmp_path):
    job=cfg(tmp_path)
    summary=train_run(job,download=False)
    assert summary["status"]=="completed"
    assert 0<=summary["mean_prequential_brier"]<=2
    assert 0<=summary["final_mean_brier"]<=2
    evaluations=[json.loads(x) for x in (
        tmp_path/"test"/"evaluations.jsonl").read_text().splitlines()]
    assert all(len(ev["briers"])==job.stream.num_domains for ev in evaluations)
    assert all(all(0<=v<=2 for v in ev["briers"]) for ev in evaluations)
    assert validate_run(job.output_dir)["valid"]


def test_brier_tampering_fails_scientific_audit(tmp_path):
    job=cfg(tmp_path)
    train_run(job,download=False)
    source=tmp_path/"test"/"evaluations.jsonl"
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    rows[-1]["briers"][0]=3.0
    source.write_text("".join(json.dumps(v)+"\n" for v in rows))
    audit=validate_run(job.output_dir)
    assert not audit["valid"]
    assert any("briers" in item for item in audit["problems"])


def test_summary_brier_tampering_rejected(tmp_path):
    job=cfg(tmp_path)
    train_run(job,download=False)
    source=tmp_path/"test"/"summary.json"
    summary=json.loads(source.read_text())
    summary["mean_prequential_brier"]+=0.1
    source.write_text(json.dumps(summary))
    audit=validate_run(job.output_dir)
    assert not audit["valid"]
    assert any("mean_prequential_brier" in item for item in audit["problems"])
