"""Adaptation event export preserves censoring and evaluator target identity."""
import csv
from dataclasses import replace

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import aggregate,write_plan,validate_run
from drift_aware_bgd.training import train_run
from drift_aware_bgd.analysis import METRICS


def test_validated_aggregation_emits_confirmed_and_censored_event_rows(tmp_path):
    base=RunConfig()
    job=replace(
        base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
            total_steps=12,transition_steps=2,batch_size=8,
            validation_size=0,max_eval_examples=12),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        device="cpu",output_dir=str(tmp_path/"run"),
        checkpoint_interval=6,evaluation_interval=6)
    summary=train_run(job,download=False,adaptation_targets={0:.7,1:.7})
    assert validate_run(job.output_dir)["valid"]
    plan=tmp_path/"plan.jsonl"
    write_plan([job],plan)
    results=aggregate(plan,tmp_path/"aggregate")
    assert results["validated"]==1
    with (tmp_path/"aggregate"/"adaptation_events.csv").open(newline="") as stream:
        events=list(csv.DictReader(stream))
    assert len(events)==len(summary["adaptation"]["events"])
    assert events
    assert all(e["adaptation_targets_sha256"]==summary["adaptation_targets_sha256"]
               for e in events)
    assert all(e["status"] in {
        "attained","right_censored","already_at_target",
        "not_observed","missing_target"} for e in events)
    assert {e["event_index"] for e in events} == {
        str(e["transition"]) for e in summary["adaptation"]["events"]}


def test_aggregate_exports_recall_beside_detection_delay(tmp_path):
    """Delay averages matched events only, so it is unreadable without recall."""
    base=RunConfig()
    job=replace(
        base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
            total_steps=12,transition_steps=2,batch_size=8,
            validation_size=0,max_eval_examples=12),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        device="cpu",output_dir=str(tmp_path/"run"),
        checkpoint_interval=6,evaluation_interval=6)
    summary=train_run(job,download=False)
    plan=tmp_path/"plan.jsonl"
    write_plan([job],plan)
    aggregate(plan,tmp_path/"aggregate")
    with (tmp_path/"aggregate"/"all_validated_runs.csv").open(newline="") as stream:
        row=next(csv.DictReader(stream))
    detection=summary["detection"]
    for column,key in (("detection_recall","recall"),("detection_f1","f1"),
                       ("detection_matched","matched"),
                       ("detection_transition_count","transition_count")):
        value=detection[key]
        assert row[column]==("" if value is None else str(value))
    assert {"detection_recall","detection_delay","false_alarms_per_1000"}<=METRICS
