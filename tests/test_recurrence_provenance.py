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
    assert refs[1] < stream.schedule.transitions()[-1]["start"]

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
