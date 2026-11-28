from scripts.research_recovery.analyze_track_a_characterization import (
    aggregate_conditions,
    incomplete_run_status,
)


def test_active_resume_overrides_a_prior_failure_artifact():
    status, historical = incomplete_run_status(
        {},
        {"type": "RuntimeError", "error": "old attempt failed"},
        {"classification": "in_progress"},
    )
    assert status == "in_progress"
    assert historical is True


def test_terminal_scheduler_failure_overrides_historical_failure_artifact():
    status, historical = incomplete_run_status(
        {},
        {"type": "FloatingPointError", "error": "old numerical failure"},
        {"classification": "resource_failure"},
    )
    assert status == "resource_failure"
    assert historical is True


def test_execution_failure_overrides_stale_numerical_artifact():
    status, historical = incomplete_run_status(
        {},
        {"type": "FloatingPointError", "error": "old numerical failure"},
        {"classification": "execution_failure"},
    )
    assert status == "execution_failure"
    assert historical is True


def test_resource_failure_artifact_remains_resource_failure():
    status, historical = incomplete_run_status(
        {},
        {"type": "RuntimeError", "error": "CUDA out of memory"},
        {"classification": "resource_failure"},
    )
    assert status == "resource_failure"
    assert historical is False


def test_aggregate_retains_planned_condition_with_zero_valid_seeds():
    empty_condition = {"scenario": "balanced", "transition_steps": 200}
    valid_condition = {"scenario": "pulse", "transition_steps": 100}
    run_rows = [
        {"condition": empty_condition, "seed": 9706, "output_dir": "a",
         "role": "original", "status": "not_started", "metrics": {}},
        {"condition": empty_condition, "seed": 9707, "output_dir": "b",
         "role": "original", "status": "execution_failure", "metrics": {},
         "scheduler_attempt": {"classification": "execution_failure"}},
        {"condition": valid_condition, "seed": 9706, "output_dir": "c",
         "role": "original", "status": "completed_validated",
         "scheduler_attempt": {"classification": "successful_exit",
                               "scheduler": "threadcap_handoff",
                               "runtime_profile": "one_thread_intra_inter_v1"},
         "metrics": {"mean_prequential_nll": 1.25}},
    ]
    aggregates = aggregate_conditions(run_rows, [run_rows[2]])
    assert len(aggregates) == 2
    empty = next(row for row in aggregates if row["condition"] == empty_condition)
    valid = next(row for row in aggregates if row["condition"] == valid_condition)
    assert empty["n_planned_seeds"] == 2
    assert empty["n_valid_seeds"] == 0
    assert empty["seeds_without_validated_run"] == [9706, 9707]
    assert empty["attempt_status_counts"] == {"execution_failure": 1, "not_started": 1}
    assert empty["mean_prequential_nll_mean"] is None
    assert valid["n_valid_seeds"] == 1
    assert valid["mean_prequential_nll_mean"] == 1.25
    assert valid["seed_attempt_status"]["9706"][0]["runtime_profile"] == "one_thread_intra_inter_v1"


def test_successful_worker_exit_without_summary_is_not_a_valid_completion():
    status, historical = incomplete_run_status(
        {},
        {},
        {"classification": "successful_exit"},
    )
    assert status == "execution_failure"
    assert historical is False


def test_threadcap_handoff_ledger_overlays_adopted_and_new_attempts():
    from scripts.research_recovery.analyze_track_a_characterization import (
        merge_resume_queue_attempts,
    )

    rows = [
        {"output_dir": "old-run", "source_plan": "plan.jsonl", "source_index": 4},
        {"output_dir": "new-run", "source_plan": "plan.jsonl", "source_index": 5},
    ]
    resume_events = [
        {"action": "launch", "task": 0, "log": "old.log"},
    ]
    handoff_events = [
        {"action": "adopt", "task": 0, "pid": 123},
        {"action": "finish", "task": 0, "pid": 123,
         "classification": "success", "summary_exists": True},
        {"action": "launch", "task": 1, "source_plan": "plan.jsonl",
         "source_index": 5, "output_dir": "new-run", "log": "new.log",
         "thread_runtime": "one_thread_intra_inter_v1"},
    ]

    attempts = merge_resume_queue_attempts(rows, resume_events, handoff_events)
    assert attempts["old-run"]["classification"] == "successful_exit"
    assert attempts["old-run"]["runtime_profile"] == "legacy_uncapped_adopted"
    assert attempts["new-run"]["classification"] == "in_progress"
    assert attempts["new-run"]["runtime_profile"] == "one_thread_intra_inter_v1"
    assert attempts["new-run"]["scheduler"] == "threadcap_handoff"


def test_threadcap_handoff_failure_overlays_prior_launch():
    from scripts.research_recovery.analyze_track_a_characterization import (
        merge_resume_queue_attempts,
    )

    rows = [{"output_dir": "retry", "source_plan": "plan.jsonl", "source_index": 9}]
    resume_events = [{"action": "launch", "task": 0, "log": "prior.log"}]
    handoff_events = [
        {"action": "adopt", "task": 0, "pid": 124},
        {"action": "finish", "task": 0, "pid": 124,
         "classification": "resource_failure", "summary_exists": False},
    ]
    attempts = merge_resume_queue_attempts(rows, resume_events, handoff_events)
    assert attempts["retry"]["classification"] == "resource_failure"


def test_v2_retry_launch_supersedes_prior_failure_until_retry_finishes():
    from scripts.research_recovery.analyze_track_a_characterization import (
        merge_resume_queue_attempts,
    )

    rows = [{"output_dir": "retry", "source_plan": "plan.jsonl", "source_index": 9}]
    resume_events = [{"action": "launch", "task": 0, "log": "first.log"}]
    prior_handoff = [
        {"action": "adopt", "task": 0, "pid": 124},
        {"action": "finish", "task": 0, "pid": 124,
         "classification": "scientific_numerical_failure", "summary_exists": False},
        {"action": "retry_queued", "task": 0, "attempt": 2},
        {"action": "launch", "task": 0, "pid": 125,
         "source_plan": "plan.jsonl", "source_index": 9, "output_dir": "retry",
         "log": "retry.log", "thread_runtime": "one_thread_intra_inter_v2"},
    ]

    active = merge_resume_queue_attempts(rows, resume_events, prior_handoff)["retry"]
    assert active["classification"] == "in_progress"
    assert active["log"] == "retry.log"
    assert active["runtime_profile"] == "one_thread_intra_inter_v2"

    complete = merge_resume_queue_attempts(
        rows,
        resume_events,
        prior_handoff + [
            {"action": "finish", "task": 0, "pid": 125,
             "classification": "success", "summary_exists": True},
        ],
    )["retry"]
    assert complete["classification"] == "successful_exit"
    assert complete["log"] == "retry.log"
