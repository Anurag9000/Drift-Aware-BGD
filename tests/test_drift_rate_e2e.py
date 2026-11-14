"""Evaluator-only drift-rate diagnostics survive training, auditing and aggregation."""
from dataclasses import replace
import csv
import json

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import validate_run,aggregate,write_plan


def job(tmp_path):
    base=RunConfig()
    return replace(base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
                       total_steps=10,transition_steps=2,batch_size=8,
                       max_eval_examples=12,validation_size=0),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        output_dir=str(tmp_path/"run"),device="cpu",
        checkpoint_interval=5,evaluation_interval=5)


def test_rate_response_report_is_reconstructed_by_artifact_auditor(tmp_path):
    cfg=job(tmp_path)
    summary=train_run(cfg,download=False)
    assert summary["latent_rate_diagnostics"]["positive_truth_updates"]>0
    audit=validate_run(cfg.output_dir)
    assert audit["valid"],audit

    path=tmp_path/"run"/"summary.json"
    changed=json.loads(path.read_text())
    changed["latent_rate_diagnostics"]["average_precision"]=.12345
    path.write_text(json.dumps(changed))
    audit=validate_run(cfg.output_dir)
    assert not audit["valid"]
    assert any("latent_rate_diagnostics" in x for x in audit["problems"])


def test_rare_rate_diagnostics_propagate_to_aggregated_csv(tmp_path):
    cfg=job(tmp_path)
    summary=train_run(cfg,download=False)
    plan=tmp_path/"plan.jsonl"
    write_plan([cfg],plan)
    aggregate(plan,tmp_path/"aggregated")
    with (tmp_path/"aggregated"/"all_validated_runs.csv").open(newline="") as f:
        row=list(csv.DictReader(f))[0]
    assert float(row["latent_rate_change_prevalence"])==(
        summary["latent_rate_diagnostics"]["positive_truth_fraction"])
    assert row["gaussian_population_rate_average_precision"] in ("","None")
