#!/usr/bin/env python3
"""Summarize event-specific Track A metrics without treating cells as IID."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/research_recovery/track_a_analysis_20261127_v6/report.json"
OUT = ROOT / "results/research_recovery/track_a_event_analysis_20261127_v7"


def summarize(values):
    values = [float(x) for x in values if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    report = json.loads(INPUT.read_text())
    excluded = {r["output_dir"] for r in report.get("duplicate_completed_seed_rows_excluded", [])}
    selected = [r for r in report["runs"]
                if r["status"] == "completed_validated" and r["output_dir"] not in excluded]
    if len(selected) != report["validated_condition_seed_count"]:
        raise SystemExit("selected completed rows do not match report's validated count")

    recurrence_events, transient_rows = [], []
    for run in selected:
        condition = run["condition"]
        common = {
            "output_dir": run["output_dir"], "role": run["role"],
            "scenario": condition["scenario"], "seed": run["seed"],
            "severity": condition["severity"],
            "transition_steps": condition["transition_steps"],
            "fixed_hold_steps": condition["fixed_hold_steps"],
            "visit_domains": json.dumps(condition["visit_domains"]),
            "visit_holds": json.dumps(condition["visit_holds"]),
        }
        if condition["scenario"] == "custom_visits":
            for event in run.get("recurrence") or []:
                recurrence_events.append({
                    **common,
                    "transition": event.get("transition"),
                    "returning_domain": event.get("returning_domain"),
                    "destination": event.get("destination"),
                    "return_start": event.get("return_start"),
                    "window_end": event.get("window_end"),
                    "accuracy_before_return": event.get("accuracy_before_return"),
                    "accuracy_at_window_end": event.get("accuracy_at_window_end"),
                    "peak_accuracy_during_return": event.get("peak_accuracy_during_return"),
                    "change_after_return": event.get("change_after_return"),
                })
        tr = run.get("transient_recovery")
        if isinstance(tr, dict) and tr.get("status") == "ok":
            transient_rows.append({
                **common,
                **{k: tr.get(k) for k in (
                    "home_domain", "excursion_domain", "outbound_onset_step",
                    "return_onset_step", "reference_accuracy",
                    "accuracy_immediately_before_return", "minimum_accuracy_during_pulse",
                    "maximum_transient_damage", "mean_time_weighted_transient_damage",
                    "pre_return_damage", "final_accuracy",
                    "final_accuracy_minus_pre_pulse_reference", "recovery_status",
                    "recovery_delay_after_return_end", "right_censored")},
            })

    OUT.mkdir(parents=True)
    for name, rows in (("recurrence_events.csv", recurrence_events),
                       ("transient_recovery_runs.csv", transient_rows)):
        fields = sorted({k for row in rows for k in row})
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    returns = [r for r in recurrence_events if r.get("returning_domain") is True]
    pulse_runs = [r for r in selected if r["condition"]["scenario"] == "pulse"]
    recovery_status = Counter(r.get("recovery_status", "missing") for r in transient_rows)
    rate_rows = [r.get("rate_tracking", {}) for r in selected
                 if isinstance(r.get("rate_tracking"), dict)]
    rate_corr = [r.get("rate_correlation") for r in rate_rows]
    rate_spear = [r.get("rate_spearman") for r in rate_rows]
    metric = lambda name: [r["metrics"].get(name) for r in selected]
    summary = {
        "classification": "descriptive source-original BGD event analysis; no inferential tests",
        "input": str(INPUT.relative_to(ROOT)),
        "validated_condition_seed_records": len(selected),
        "records_by_scenario": dict(Counter(r["condition"]["scenario"] for r in selected)),
        "recurrence": {
            "runs_with_event_records": sum(
                bool(r.get("recurrence")) for r in selected
                if r["condition"]["scenario"] == "custom_visits"),
            "event_rows": len(recurrence_events),
            "return_event_rows": len(returns),
            "change_after_return_accuracy": summarize([r.get("change_after_return") for r in returns]),
            "pre_return_accuracy": summarize([r.get("accuracy_before_return") for r in returns]),
            "window_end_accuracy": summarize([r.get("accuracy_at_window_end") for r in returns]),
            "note": "return episodes span correlated condition cells and repeated seeds; descriptive only"
        },
        "transient_recovery": {
            "validated_pulse_condition_seed_records": len(pulse_runs),
            "metric_rows": len(transient_rows),
            "recovery_status_counts": dict(sorted(recovery_status.items())),
            "maximum_transient_damage": summarize([r.get("maximum_transient_damage") for r in transient_rows]),
            "mean_time_weighted_transient_damage": summarize([r.get("mean_time_weighted_transient_damage") for r in transient_rows]),
            "pre_return_damage": summarize([r.get("pre_return_damage") for r in transient_rows]),
            "final_minus_reference_accuracy": summarize([r.get("final_accuracy_minus_pre_pulse_reference") for r in transient_rows]),
            "note": "20k-step summaries; condition cells share stream seeds, so records are not IID"
        },
        "rate_tracking": {
            "correlation": summarize(rate_corr),
            "spearman": summarize(rate_spear),
            "estimated_rate_proxy_mean": summarize([r.get("estimated_rate_proxy_mean") for r in rate_rows]),
            "true_rate_proxy_mean": summarize([r.get("true_rate_proxy_mean") for r in rate_rows]),
            "correlation_records_present": sum(
                isinstance(r.get("rate_correlation"), (int, float)) for r in rate_rows),
            "n_records": len(rate_rows)
        },
        "predictive_and_retention_descriptives": {
            name: summarize(metric(name)) for name in (
                "mean_prequential_nll", "mean_prequential_accuracy",
                "mean_prequential_brier", "final_mean_ece", "final_mean_brier",
                "final_mean_forgetting", "mean_retention_auc",
                "posterior_std_mean", "posterior_plasticity_ratio_mean",
                "wall_seconds", "peak_cuda_allocated_bytes")
        },
        "limitations": [
            "all 67 planned conditions have incomplete five-seed coverage",
            "no confirmatory p-values",
            "failure/retry paths and repeated seeds are correlated",
            "independent adaptation targets were not supplied, so adaptation latency is unavailable",
            "the result is source-original BGD characterization and does not compare VG-BGD methods"
        ],
        "artifacts": ["recurrence_events.csv", "transient_recovery_runs.csv"]
    }
    summary_path = OUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    def file_record(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        return {"path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size, "sha256": h.hexdigest()}

    manifest = {
        "schema": "drift-aware-bgd-track-a-event-analysis-manifest-v1",
        "classification": "descriptive source-original BGD event summary; no inferential tests",
        "source_analysis_report": file_record(INPUT),
        "analysis_script": file_record(Path(__file__).resolve()),
        "outputs": [file_record(OUT / name) for name in (
            "recurrence_events.csv", "transient_recovery_runs.csv", "summary.json")],
        "selected_condition_seed_records": len(selected),
        "metrics": {
            "custom_visit_event_rows": len(recurrence_events),
            "custom_visit_return_events": len(returns),
            "transient_records": len(transient_rows)
        },
        "limits": summary["limitations"]
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "output": str(OUT.relative_to(ROOT)),
        "selected": len(selected),
        "recurrence_events": len(recurrence_events),
        "transient_runs": len(transient_rows),
        "recovery_status": dict(sorted(recovery_status.items()))
    }, indent=2))


if __name__ == "__main__":
    main()
