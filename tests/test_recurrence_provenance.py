def test_recurrence_reference_is_first_stable_visit():
    from drift_aware_bgd.config import StreamConfig
    from drift_aware_bgd.data import TaskFreeStream, make_synthetic
    from drift_aware_bgd.training import _hold_reference_steps
    cfg = StreamConfig(name="synthetic", scenario="recurrence", num_domains=2,
                       total_steps=24, transition_steps=2, batch_size=8,
                       validation_size=0)
    train, _, _ = make_synthetic(cfg)
    stream = TaskFreeStream(cfg, *train)
    refs = _hold_reference_steps(stream)
    assert refs[0] < stream.schedule.transitions()[-1]["start"]
    assert refs[1] <= stream.schedule.transitions()[-1]["start"]

def test_return_metrics_do_not_look_past_next_transition():
    from drift_aware_bgd.metrics import recurrence_metrics
    events = [{"index":0,"from_domain":0,"to_domain":1,"start":4,"end":5},
              {"index":1,"from_domain":1,"to_domain":0,"start":9,"end":10},
              {"index":2,"from_domain":0,"to_domain":1,"start":15,"end":16}]
    rows = [{"step":0,"accuracies":[.7,.1]},
            {"step":4,"accuracies":[.7,.2]},
            {"step":9,"accuracies":[.4,.8]},
            {"step":10,"accuracies":[.3,.7]},
            {"step":14,"accuracies":[.8,.6]},
            {"step":15,"accuracies":[.7,.6]},
            {"step":20,"accuracies":[.1,.9]}]
    metrics = recurrence_metrics(rows, events)
    assert metrics[1]["returning_domain"] is True
    assert metrics[1]["accuracy_at_window_end"] == .7
    assert metrics[1]["peak_accuracy_during_return"] == .8
    assert metrics[1]["window_end"] == 15

def test_balanced_integrity_rejects_hidden_source_tampering(tmp_path):
    import json
    from dataclasses import replace
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.training import train_run
    from drift_aware_bgd.experiments import validate_run
    base = RunConfig()
    cfg = replace(base,
        stream=replace(base.stream, name="synthetic", num_domains=2,
                       total_steps=8, transition_steps=2, batch_size=6,
                       validation_size=0, max_eval_examples=10),
        bgd=replace(base.bgd, mc_samples=1, prediction_samples=1),
        detector=replace(base.detector, warmup_steps=2),
        output_dir=str(tmp_path/"run"), device="cpu",
        evaluation_interval=4, checkpoint_interval=4)
    train_run(cfg)
    assert validate_run(cfg.output_dir)["valid"]
    truth_path = tmp_path/"run"/"environment_truth.jsonl"
    records = [json.loads(x) for x in truth_path.read_text().splitlines()]
    records[0]["source_domain_counts"] = [0, cfg.stream.batch_size]
    truth_path.write_text("\\n".join(json.dumps(x) for x in records)+"\\n")
    verdict = validate_run(cfg.output_dir)
    assert not verdict["valid"]
    assert any("source composition" in x.lower() for x in verdict["problems"])
