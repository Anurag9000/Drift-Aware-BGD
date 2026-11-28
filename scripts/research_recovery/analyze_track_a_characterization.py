#!/usr/bin/env python3
"""Provenance-aware synthesis for completed Track A original-BGD cohorts."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.trace_integrity import file_record as artifact_digest

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "results/research_recovery/track_a_analysis_input_ledger_20261127_v1.json"
OUT = ROOT / "results/research_recovery/track_a_analysis_20261124"

def file_record(path: Path) -> dict:
    path = path.resolve()
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
            size += len(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": size,
            "sha256": h.hexdigest()}


def digest(path: str | Path) -> dict[str, int | str]:
    return artifact_digest(path)


def trace_audit(output_dir: str | Path, summary: dict, total_steps: int) -> list[str]:
    root = Path(output_dir)
    problems = []
    trace_names = ("prequential.jsonl", "environment_truth.jsonl", "evaluations.jsonl")
    recorded = summary.get("completed_trace_hashes")
    if not isinstance(recorded, dict) or set(recorded) != set(trace_names):
        problems.append("missing or incomplete completed trace digests")
    else:
        for name in trace_names:
            try:
                actual = digest(root / name)
            except (OSError, ValueError) as exc:
                problems.append(f"trace digest unavailable for {name}: {exc}")
                continue
            if actual != recorded[name]:
                problems.append(f"trace digest mismatch for {name}")
    for name in ("prequential.jsonl", "environment_truth.jsonl"):
        try:
            with (root / name).open(encoding="utf-8") as stream:
                count = sum(1 for line in stream if line.strip())
            if count != total_steps:
                problems.append(f"{name} row count mismatch")
        except OSError as exc:
            problems.append(f"{name} unavailable: {exc}")
    checkpoint_record = summary.get("completed_checkpoint_record")
    if not isinstance(checkpoint_record, dict):
        problems.append("missing completed checkpoint digest")
    else:
        try:
            actual = digest(root / "training_checkpoint.pt")
        except (OSError, ValueError) as exc:
            problems.append(f"checkpoint digest unavailable: {exc}")
        else:
            if actual != checkpoint_record:
                problems.append("checkpoint digest mismatch")
    return problems


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def condition(config: dict) -> dict:
    stream = config["stream"]
    keys = ("scenario", "name", "severity", "transition_steps",
            "fixed_hold_steps", "switch_count", "ramp", "ramp_power",
            "pulse_steps", "visit_domains", "visit_holds")
    return {key: stream.get(key) for key in keys}

def scalar_metrics(summary: dict) -> dict:
    retention = summary.get("retention") or {}
    posterior = summary.get("posterior") or {}
    return {
        "mean_prequential_nll": summary.get("mean_prequential_nll"),
        "mean_prequential_accuracy": summary.get("mean_prequential_accuracy"),
        "mean_prequential_brier": summary.get("mean_prequential_brier"),
        "final_mean_forgetting": retention.get("mean_final_forgetting"),
        "mean_reference_to_final_forgetting": retention.get("mean_reference_to_final_forgetting"),
        "mean_max_forgetting": retention.get("mean_max_forgetting"),
        "mean_retention_auc": retention.get("mean_retention_auc"),
        "final_mean_accuracy_seen": retention.get("final_mean_accuracy_seen"),
        "final_mean_accuracy_all_domains": retention.get("final_mean_accuracy_all_domains"),
        "final_mean_ece": summary.get("final_mean_ece"),
        "final_mean_brier": summary.get("final_mean_brier"),
        "posterior_std_mean": posterior.get("std_mean"),
        "posterior_plasticity_ratio_mean": posterior.get("plasticity_ratio_mean"),
        "posterior_plasticity_fraction_below_50pct": posterior.get("plasticity_fraction_below_50pct"),
        "posterior_entropy_nats_per_parameter": posterior.get("posterior_entropy_nats_per_parameter"),
        "gradient_conflict_mean": summary.get("mean_gradient_conflict"),
        "wall_seconds": summary.get("wall_seconds"),
        "peak_cuda_allocated_bytes": summary.get("peak_cuda_allocated_bytes"),
    }

def incomplete_run_status(summary: dict, failure: dict, scheduler_attempt: dict | None):
    attempt_status = (scheduler_attempt or {}).get("classification")
    failure_statuses = ("resource_failure", "scientific_failure", "execution_failure")
    if failure:
        if attempt_status == "in_progress":
            return "in_progress", True
        if attempt_status == "successful_exit":
            return str(summary.get("status", "execution_failure")), True
        # Scheduler classifications are tied to the latest attempt. A failure.json
        # can remain from an older attempt in a reused output directory, so never
        # let that historical artifact overwrite a terminal scheduler outcome.
        artifact_status = ("scientific_failure" if (
            "FloatingPointError" in failure.get("type", "")
            or "nonfinite" in failure.get("error", "").lower()
            or "non-finite" in failure.get("error", "").lower()
            or "posterior" in failure.get("error", "").lower()
        ) else "resource_failure" if (
            "out of memory" in failure.get("error", "").lower()
            or "cuda" in failure.get("error", "").lower()
            or "cublas" in failure.get("error", "").lower()
        ) else "execution_failure")
        if attempt_status in failure_statuses:
            return attempt_status, artifact_status != attempt_status
        status = artifact_status
        return status, False
    if summary:
        if attempt_status in (*failure_statuses, "in_progress"):
            return attempt_status, False
        return str(summary.get("status", "partial")), False
    if scheduler_attempt:
        if attempt_status == "successful_exit":
            return "execution_failure", False
        return attempt_status or "not_started", False
    return "not_started", False


def merge_resume_queue_attempts(resume_rows: list[dict], resume_events: list[dict],
                                 handoff_events: list[dict]) -> dict[str, dict]:
    """Reconcile retries in event order across resume and handoff ledgers."""
    state = {}

    def apply(event, handoff):
        action = event.get("action")
        task_index = event.get("task")
        if action not in ("launch", "adopt", "finish"):
            return
        if task_index is None or not isinstance(task_index, int) or not 0 <= task_index < len(resume_rows):
            raise ValueError("Handoff event references unknown task: " + str(task_index))
        task = resume_rows[task_index]
        item = state.setdefault(task_index, {"launch": None, "finish": None,
                                             "runtime_profile": None, "handoff": False,
                                             "adopted": False})
        if action == "launch":
            if handoff and (event.get("output_dir") != task["output_dir"]
                            or event.get("source_plan") != task["source_plan"]
                            or event.get("source_index") != task["source_index"]):
                raise ValueError("Handoff launch differs from frozen task row: " + str(task_index))
            item["launch"] = event
            item["finish"] = None
            item["runtime_profile"] = event.get("thread_runtime")
            item["handoff"] = item["handoff"] or handoff
        elif action == "adopt":
            item["adopted"] = True
            item["handoff"] = True
        else:
            item["finish"] = event
            item["handoff"] = item["handoff"] or handoff

    for event in resume_events:
        apply(event, False)
    for event in handoff_events:
        apply(event, True)

    attempts = {}
    for task_index, item in state.items():
        launch, finish = item["launch"], item["finish"]
        if launch is None:
            continue
        if finish is None:
            classification = "in_progress"
        elif finish.get("returncode") == 0 or (
                finish.get("classification") in ("success", "successful_exit")
                and finish.get("summary_exists") is True):
            classification = "successful_exit"
        else:
            classification = {
                "scientific_numerical_failure": "scientific_failure",
                "scientific_failure": "scientific_failure",
                "resource_failure": "resource_failure",
                "other_failure": "execution_failure",
                "execution_failure": "execution_failure",
            }.get(finish.get("classification"), "execution_failure")
        runtime_profile = item["runtime_profile"]
        if runtime_profile is None and item["adopted"]:
            runtime_profile = "legacy_uncapped_adopted"
        attempts[resume_rows[task_index]["output_dir"]] = {
            "classification": classification,
            "returncode": finish.get("returncode") if finish else None,
            "log": launch.get("log"),
            "runtime_profile": runtime_profile,
            "scheduler": "threadcap_handoff" if item["handoff"] else "resume_queue",
        }
    return attempts

def aggregate_conditions(run_rows: list[dict], selected: list[dict]) -> list[dict]:
    by_condition = defaultdict(list)
    for row in selected:
        by_condition[json.dumps(row["condition"], sort_keys=True)].append(row)
    planned_by_condition = defaultdict(list)
    for row in run_rows:
        planned_by_condition[json.dumps(row["condition"], sort_keys=True)].append(row)

    aggregate_rows = []
    metric_names = sorted(scalar_metrics({}).keys())
    for key in sorted(planned_by_condition):
        attempts = planned_by_condition[key]
        validated = by_condition.get(key, [])
        planned_by_seed = defaultdict(list)
        for attempt in attempts:
            planned_by_seed[int(attempt["seed"])].append(attempt)
        validated_seeds = sorted(int(row["seed"]) for row in validated)
        seed_attempt_status = {
            str(seed): [
                {"output_dir": row["output_dir"], "role": row["role"],
                 "status": row["status"],
                 "scheduler_classification": (row.get("scheduler_attempt") or {}).get("classification"),
                 "scheduler": (row.get("scheduler_attempt") or {}).get("scheduler"),
                 "runtime_profile": (row.get("scheduler_attempt") or {}).get("runtime_profile")}
                for row in sorted(rows, key=lambda item: item["output_dir"])
            ]
            for seed, rows in sorted(planned_by_seed.items())
        }
        attempt_status_counts = defaultdict(int)
        for row in attempts:
            attempt_status_counts[row["status"]] += 1
        record = {
            "condition": json.loads(key),
            "n_planned_attempts": len(attempts),
            "n_planned_seeds": len(planned_by_seed),
            "planned_seeds": sorted(planned_by_seed),
            "n_valid_seeds": len(validated),
            "validated_seeds": validated_seeds,
            "seeds_without_validated_run": sorted(set(planned_by_seed) - set(validated_seeds)),
            "attempt_status_counts": dict(sorted(attempt_status_counts.items())),
            "seed_attempt_status": seed_attempt_status,
        }
        for name in metric_names:
            values = [row["metrics"].get(name) for row in validated]
            values = [float(value) for value in values
                      if isinstance(value, (int, float)) and math.isfinite(float(value))]
            mean = sum(values) / len(values) if values else None
            record[name + "_mean"] = mean
            record[name + "_sd"] = (
                math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
                if len(values) > 1 else None
            )
        aggregate_rows.append(record)
    return aggregate_rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(LEDGER.read_text())
    plan_files = []
    for item in ledger.get("track_a_execution", []):
        candidate = item.get("plan")
        if candidate and (ROOT / candidate).is_file() and candidate not in plan_files:
            plan_files.append(candidate)

    event_by_plan = {
        "track_a_fixed_hold_original_bgd_plan_20261124.jsonl": "track_a_fixed_hold_original_bgd_scheduler_20261124.jsonl",
        "track_a_balanced_original_bgd_plan_20261124.jsonl": "track_a_balanced_original_bgd_scheduler_20261124.jsonl",
        "track_a_recurrence_transient_original_bgd_plan_20261124.jsonl": "track_a_recurrence_transient_original_bgd_scheduler_20261124.jsonl",
        "track_a_balanced_rate_severity_remaining_plan_20261124.jsonl": "track_a_balanced_rate_severity_remaining_scheduler_20261124.jsonl",
        "track_a_ramp_switch_original_bgd_plan_20261124.jsonl": "track_a_ramp_switch_original_bgd_scheduler_20261124.jsonl",
    }
    raw_plans = {name: list(load_jsonl(ROOT / name)) for name in plan_files}
    attempts_by_output = {}
    for name, rows in raw_plans.items():
        event_rel = event_by_plan.get(Path(name).name)
        for item in ledger.get("track_a_execution", []):
            if item.get("plan") == name and item.get("scheduler_event_log"):
                event_rel = item["scheduler_event_log"]
        if not event_rel:
            continue
        event_path = ROOT / "results/research_recovery" / event_rel if "/" not in event_rel else ROOT / event_rel
        if not event_path.is_file():
            continue
        ev = list(load_jsonl(event_path))
        launches = {x["index"]: x for x in ev if x.get("action") == "launch"}
        finishes = {x["index"]: x for x in ev if x.get("action") == "finish"}
        for index, launch in launches.items():
            output_dir = rows[index]["config"]["output_dir"]
            finish = finishes.get(index)
            log_path = ROOT / launch["log"]
            body = log_path.read_text(errors="replace").lower() if log_path.is_file() else ""
            if finish is None:
                classification = "in_progress"
            elif finish.get("returncode") == 0:
                classification = "successful_exit"
            elif ("out of memory" in body or "cublas_status_alloc_failed" in body
                  or "cublas_status_not_initialized" in body):
                classification = "resource_failure"
            elif ("floatingpointerror" in body or "non-finite predictive surprise" in body
                  or "invalid bgd posterior" in body):
                classification = "scientific_failure"
            else:
                classification = "execution_failure"
            attempts_by_output[output_dir] = {
                "classification": classification,
                "returncode": finish.get("returncode") if finish else None,
                "log": launch.get("log"),
            }

    # Overlay the resumed queue and post-handoff attempt state by frozen task index.
    resume_plan = ROOT / "results/research_recovery/track_a_resume_queue_plan_20261126_v1.jsonl"
    resume_events = ROOT / "results/research_recovery/track_a_resume_queue_scheduler_20261126_v1.jsonl"
    handoff_events = ROOT / "results/research_recovery/track_a_threadcap_handoff_scheduler_20261126_v1.jsonl"
    if resume_plan.is_file() and resume_events.is_file():
        resume_rows = list(load_jsonl(resume_plan))
        resume_ev = list(load_jsonl(resume_events))
        handoff_ev = list(load_jsonl(handoff_events)) if handoff_events.is_file() else []
        handoff_v2_path = ROOT / "results/research_recovery/track_a_threadcap_handoff_scheduler_20261126_v2.jsonl"
        if handoff_v2_path.is_file():
            handoff_ev.extend(load_jsonl(handoff_v2_path))
        attempts_by_output.update(
            merge_resume_queue_attempts(resume_rows, resume_ev, handoff_ev)
        )

    retry_origins = {}
    for item in ledger.get("track_a_execution", []):
        manifest_path = item.get("manifest")
        if not manifest_path or not any(
                marker in manifest_path for marker in (
                    "vram_serialized_queue_manifest",
                    "vram_process_initialized_queue_manifest",
                )):
            continue
        mp = ROOT / manifest_path
        if not mp.is_file():
            continue
        meta = json.loads(mp.read_text())
        for row in meta.get("rows", []):
            retry_origins[row["output_dir"]] = row.get("origin", "")

    planned = {}
    for plan_file in plan_files:
        for index, row in enumerate(raw_plans[plan_file]):
            config = row["config"]
            out_dir = config["output_dir"]
            if out_dir in planned:
                continue
            origin = retry_origins.get(out_dir, "")
            role = "resource_retry" if "_retry_" in origin else "original"
            planned[out_dir] = {
                "plan": plan_file, "plan_index": index,
                "planned_job_id": row["job_id"], "config": config,
                "role": role, "origin": origin,
            }

    run_rows = []
    curves_path = output / "timeseries_sampled.csv"
    curve_fields = ["output_dir", "role", "condition", "seed", "step",
                    "phase", "true_drift_rate_proxy", "prequential_nll",
                    "prequential_accuracy", "prequential_brier", "surprise_z",
                    "volatility", "rate_proxy", "gradient_conflict",
                    "posterior_kl", "added_variance_mean",
                    "plasticity_ratio_mean", "posterior_std_mean"]
    with curves_path.open("w", newline="", encoding="utf-8") as curve_file:
        curve_writer = csv.DictWriter(curve_file, fieldnames=curve_fields)
        curve_writer.writeheader()
        for out_dir, item in planned.items():
            cfg = item["config"]
            out = ROOT / out_dir
            summary_path = out / "summary.json"
            manifest_path = out / "manifest.json"
            failure_path = out / "failure.json"
            summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            total = int(cfg["stream"]["total_steps"])
            problems = []
            validation = None
            failure = json.loads(failure_path.read_text()) if failure_path.is_file() else {}
            if summary.get("status") == "completed":
                if summary.get("completed_steps") != total or summary.get("total_steps") != total:
                    problems.append("summary completion count mismatch")
                if manifest.get("status") != "completed":
                    problems.append("manifest is not completed")
                if summary.get("code_fingerprint") != manifest.get("code_fingerprint"):
                    problems.append("summary/manifest source fingerprint mismatch")
                if summary.get("completed_checkpoint_record") != manifest.get("completed_checkpoint_record"):
                    problems.append("summary/manifest completed checkpoint record mismatch")
                planned_cfg = RunConfig.from_dict(cfg)
                planned_digest = planned_cfg.digest()
                if item["planned_job_id"] != planned_digest[:16]:
                    problems.append("plan row job ID does not match planned configuration")
                if manifest.get("config_digest") != planned_digest:
                    problems.append("manifest configuration digest differs from frozen plan")
                problems.extend(trace_audit(out, summary, total))
                validation = validate_run(out)
                if validation.get("config_digest") != planned_digest:
                    problems.append("validator configuration digest differs from frozen plan")
                if not validation.get("valid"):
                    problems.extend("full run validator: " + problem
                                    for problem in validation.get("problems", []))
                status = "completed_validated" if not problems else "completed_integrity_problem"
            else:
                status, failure_is_historical = incomplete_run_status(
                    summary, failure, attempts_by_output.get(out_dir)
                )
            stream = cfg["stream"]
            row = {
                "output_dir": out_dir, "role": item["role"], "origin": item["origin"],
                "source_plan": item["plan"], "plan_index": item["plan_index"],
                "planned_job_id": item["planned_job_id"], "condition": condition(cfg),
                "seed": cfg["seed"], "total_steps": total,
                "completed_steps": summary.get("completed_steps", failure.get("completed_steps")),
                "status": status, "failure": failure,
                "failure_artifact_is_historical": failure_is_historical if summary.get("status") != "completed" else False,
                "integrity_problems": problems,
                "full_run_validator": validation,
                "scheduler_attempt": attempts_by_output.get(out_dir),
                "metrics": scalar_metrics(summary) if summary else {},
                "adaptation": summary.get("adaptation"),
                "rate_tracking": summary.get("rate_tracking"),
                "recurrence": summary.get("recurrence"),
                "transient_recovery": summary.get("transient_recovery"),
                "summary_path": str(summary_path.relative_to(ROOT)) if summary_path.exists() else None,
            }
            run_rows.append(row)

            if status != "completed_validated":
                continue
            env_by_step = {int(r["step"]): r for r in load_jsonl(out / "environment_truth.jsonl")}
            for point in load_jsonl(out / "prequential.jsonl"):
                step = int(point["step"])
                if step != 1 and step != total and step % 100 != 0:
                    continue
                truth = env_by_step.get(step, {})
                post = point.get("posterior") or {}
                curve_writer.writerow({
                    "output_dir": out_dir, "role": item["role"],
                    "condition": json.dumps(condition(cfg), sort_keys=True),
                    "seed": cfg["seed"], "step": step,
                    "phase": truth.get("phase"),
                    "true_drift_rate_proxy": truth.get("true_drift_rate_proxy"),
                    "prequential_nll": point.get("prequential_nll"),
                    "prequential_accuracy": point.get("prequential_accuracy"),
                    "prequential_brier": point.get("prequential_brier"),
                    "surprise_z": point.get("surprise_z"),
                    "volatility": point.get("volatility"),
                    "rate_proxy": point.get("rate_proxy"),
                    "gradient_conflict": point.get("gradient_conflict"),
                    "posterior_kl": point.get("posterior_kl"),
                    "added_variance_mean": point.get("added_variance_mean"),
                    "plasticity_ratio_mean": post.get("plasticity_ratio_mean"),
                    "posterior_std_mean": post.get("std_mean"),
                })

    # Keep one completed trajectory per condition and development seed.
    grouped = defaultdict(list)
    for row in run_rows:
        if row["status"] == "completed_validated":
            key = (json.dumps(row["condition"], sort_keys=True), int(row["seed"]))
            grouped[key].append(row)
    selected = []
    duplicate_seed_rows = []
    for key, candidates in grouped.items():
        candidates.sort(key=lambda x: (x["role"] != "original", x["output_dir"]))
        selected.append(candidates[0])
        duplicate_seed_rows.extend(x for x in candidates[1:])

    aggregate_rows = aggregate_conditions(run_rows, selected)
    runtime_profile_counts = defaultdict(int)
    for row in run_rows:
        attempt = row.get("scheduler_attempt") or {}
        if attempt:
            runtime_profile_counts[attempt.get("runtime_profile") or "unrecorded_legacy"] += 1

    def write_csv(path: Path, rows: list[dict]):
        flat = []
        for row in rows:
            flat.append({k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                         for k, v in row.items()})
        fields = sorted({k for row in flat for k in row})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(flat)

    write_csv(output / "runs.csv", run_rows)
    write_csv(output / "condition_aggregates.csv", aggregate_rows)
    report = {
        "classification": "Track A source-original BGD baseline characterization; not a VG-BGD comparison",
        "plans": plan_files, "planned_output_count": len(planned),
        "status_counts": {status: sum(r["status"] == status for r in run_rows)
                          for status in sorted({r["status"] for r in run_rows})},
        "historical_failure_artifact_count": sum(
            bool(r.get("failure_artifact_is_historical")) for r in run_rows),
        "latest_scheduler_classification_counts": dict(sorted(
            Counter((r.get("scheduler_attempt") or {}).get("classification", "unlogged")
                    for r in run_rows).items())),
        "execution_runtime_profile_counts": dict(sorted(runtime_profile_counts.items())),
        "validated_condition_seed_count": len(selected),
        "planned_condition_count": len(aggregate_rows),
        "conditions_with_zero_valid_seeds": [
            row["condition"] for row in aggregate_rows if row["n_valid_seeds"] == 0
        ],
        "conditions_with_incomplete_seed_coverage": [
            {"condition": row["condition"],
             "n_valid_seeds": row["n_valid_seeds"],
             "n_planned_seeds": row["n_planned_seeds"]}
            for row in aggregate_rows
            if row["n_valid_seeds"] < row["n_planned_seeds"]
        ],
        "duplicate_completed_seed_rows_excluded_from_aggregates": [
            {"output_dir": r["output_dir"], "condition": r["condition"], "seed": r["seed"]}
            for r in duplicate_seed_rows
        ],
        "inference_limit": "Five development seeds are descriptive; no confirmatory p-values are computed.",
        "artifacts": {"runs_csv": "runs.csv", "condition_aggregates_csv": "condition_aggregates.csv",
                      "timeseries_sampled_csv": "timeseries_sampled.csv"},
        "runs": run_rows, "condition_aggregates": aggregate_rows,
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    input_paths = [LEDGER] + [ROOT / name for name in plan_files]
    for item in ledger.get("track_a_execution", []):
        for field in ("scheduler_event_log",):
            value = item.get(field)
            if value:
                path = ROOT / value if "/" in value else ROOT / "results/research_recovery" / value
                if path.is_file(): input_paths.append(path)
    for rel in (
        "results/research_recovery/track_a_resume_queue_plan_20261126_v1.jsonl",
        "results/research_recovery/track_a_resume_queue_scheduler_20261126_v1.jsonl",
        "results/research_recovery/track_a_threadcap_handoff_scheduler_20261126_v1.jsonl",
        "results/research_recovery/track_a_threadcap_handoff_scheduler_20261126_v2.jsonl",
    ):
        path = ROOT / rel
        if path.is_file(): input_paths.append(path)
    unique_inputs = sorted({path.resolve() for path in input_paths if path.is_file()})
    outputs = [output / name for name in (
        "runs.csv", "condition_aggregates.csv", "timeseries_sampled.csv", "report.json")]
    manifest = {
        "schema": "drift-aware-bgd-track-a-characterization-manifest-v1",
        "classification": "source-original BGD characterization; not a VG-BGD comparison",
        "analysis_script": file_record(Path(__file__).resolve()),
        "inputs": [file_record(path) for path in unique_inputs],
        "outputs": [file_record(path) for path in outputs],
        "planned_output_count": len(planned),
        "status_counts": report["status_counts"],
        "validated_condition_seed_count": len(selected),
        "planned_condition_count": len(aggregate_rows),
        "conditions_with_zero_valid_seeds": len(report["conditions_with_zero_valid_seeds"]),
        "conditions_with_incomplete_seed_coverage": len(report["conditions_with_incomplete_seed_coverage"]),
        "inference_limit": report["inference_limit"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output.relative_to(ROOT)),
                      "planned": len(planned), "validated": len(selected),
                      "planned_conditions": len(aggregate_rows),
                      "conditions_with_zero_valid_seeds": len(report["conditions_with_zero_valid_seeds"]),
                      "status_counts": report["status_counts"]}, indent=2))

if __name__ == "__main__":
    main()
