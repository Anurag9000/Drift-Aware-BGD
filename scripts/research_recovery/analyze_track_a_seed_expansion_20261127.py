#!/usr/bin/env python3
"""Fail-closed provenance and descriptive analysis for the 335-job Track A cohort."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127.jsonl"
DEFAULT_EVENTS = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_events.jsonl"
DEFAULT_OUT = ROOT / "results/research_recovery/track_a_seed_expansion_analysis_20261127_v1"
PRIOR_REPORT = ROOT / "results/research_recovery/track_a_analysis_20261127_v6/report.json"
PRIOR_MANIFEST = ROOT / "results/research_recovery/track_a_analysis_20261127_v6/manifest.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{number}: {exc}") from exc
    return rows


def condition(config: dict) -> dict:
    stream = config["stream"]
    keys = ("scenario", "name", "severity", "transition_steps", "fixed_hold_steps",
            "switch_count", "ramp", "ramp_power", "pulse_steps", "visit_domains", "visit_holds")
    return {k: stream.get(k) for k in keys}


def ckey(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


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
        "posterior_entropy_nats_per_parameter": posterior.get("entropy_nats_per_parameter"),
        "gradient_conflict_mean": summary.get("mean_gradient_conflict"),
        "wall_seconds": summary.get("wall_seconds"),
        "peak_cuda_allocated_bytes": summary.get("peak_cuda_allocated_bytes"),
    }


def summarize(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None, statistics.median(values)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def verify_prior_v6() -> tuple[dict, str]:
    manifest = json.loads(PRIOR_MANIFEST.read_text())
    for group in ("inputs", "outputs"):
        for item in manifest[group]:
            path = ROOT / item["path"]
            if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
                raise ValueError(f"Prior Track A v6 artifact no longer matches its manifest: {item['path']}")
    script = manifest["analysis_script"]
    if sha(ROOT / script["path"]) != script["sha256"]:
        raise ValueError("Prior Track A v6 analyzer differs from its manifest")
    report = json.loads(PRIOR_REPORT.read_text())
    if len(report.get("runs", [])) != 360 or report.get("validated_condition_seed_count") != 249:
        raise ValueError("Prior Track A v6 report is not the expected 360-record snapshot")
    for row in report["runs"]:
        if row.get("status") == "completed_validated":
            audit = row.get("full_run_validator") or {}
            if not audit.get("valid") or audit.get("source_code_matches_current") is not True:
                raise ValueError("Prior validated row lacks current-source integrity evidence")
    return report, sha(PRIOR_MANIFEST)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    plan_path, event_path, output = args.plan.resolve(), args.events.resolve(), args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing analysis: {output}")
    plan_rows, events = jsonl(plan_path), jsonl(event_path)
    terminal = next((e for e in reversed(events) if e.get("action") == "terminal"), None)
    if terminal is None:
        raise SystemExit("Scheduler has no terminal event; analysis is premature")
    if (terminal.get("finished") != len(plan_rows) or terminal.get("queue_left") != 0
            or terminal.get("halt_reason") is not None):
        raise SystemExit("Scheduler terminal state is incomplete; resolve/retry queued jobs first")
    launch_events = [e for e in events if e.get("action") == "launch"]
    finish_events = [e for e in events if e.get("action") == "finish"]
    launches = {int(e["index"]): e for e in launch_events}
    finishes = {int(e["index"]): e for e in finish_events}
    expected = set(range(len(plan_rows)))
    if (len(launches) != len(launch_events) or len(finishes) != len(finish_events)
            or set(launches) != expected or set(finishes) != expected):
        raise SystemExit("Each planned job must have exactly one launch and finish event")

    from drift_aware_bgd.experiments import read_plan, validate_run
    from drift_aware_bgd.provenance import source_fingerprint
    configs = read_plan(plan_path)
    if len(configs) != len(plan_rows):
        raise SystemExit("Plan parser and raw row count disagree")
    prior, prior_manifest_hash = verify_prior_v6()

    all_conditions = {}
    original_attempts = defaultdict(Counter)
    original_valid = defaultdict(list)
    excluded = {r["output_dir"] for r in prior.get("duplicate_completed_seed_rows_excluded_from_aggregates", [])}
    for row in prior["runs"]:
        key = ckey(row["condition"])
        all_conditions[key] = row["condition"]
        original_attempts[key][row["status"]] += 1
        if row["status"] == "completed_validated" and row["output_dir"] not in excluded:
            original_valid[key].append({"seed": int(row["seed"]), "metrics": row["metrics"],
                                        "output_dir": row["output_dir"]})

    new_valid = defaultdict(list)
    new_attempts = defaultdict(Counter)
    status_counts = Counter()
    run_rows = []
    for i, (item, cfg) in enumerate(zip(plan_rows, configs)):
        cond = condition(cfg.as_dict())
        key = ckey(cond)
        all_conditions[key] = cond
        finish = finishes[i]
        out = ROOT / cfg.output_dir
        scheduler_class = finish.get("classification", "unknown")
        log_path = ROOT / launches[i].get("log", "")
        audit = validate_run(out) if finish.get("returncode") == 0 else {
            "valid": False, "problems": ["scheduler return code was nonzero"]}
        summary = {}
        try:
            summary = json.loads((out / "summary.json").read_text())
        except (OSError, ValueError):
            pass
        metrics = scalar_metrics(summary) if summary else {}
        if (finish.get("returncode") == 0 and audit.get("valid")
                and audit.get("source_code_matches_current") is True):
            status = "completed_validated"
            new_valid[key].append({"seed": int(cfg.seed), "metrics": metrics,
                                   "output_dir": cfg.output_dir})
        elif finish.get("returncode") == 0:
            status = "successful_exit_invalid_output"
        else:
            status = scheduler_class
        status_counts[status] += 1
        new_attempts[key][status] += 1
        run_rows.append({
            "cohort": "supplemental_9711_9715", "index": i, "job_id": item["job_id"],
            "seed": cfg.seed, "condition": cond, "output_dir": cfg.output_dir,
            "returncode": finish.get("returncode"), "scheduler_classification": scheduler_class,
            "status": status, "completed_steps": audit.get("steps"),
            "source_code_matches_current": audit.get("source_code_matches_current"),
            "integrity_problems": audit.get("problems", []), "metrics": metrics,
            "run_manifest_sha256": sha(out / "manifest.json") if (out / "manifest.json").is_file() else None,
            "log_sha256": sha(log_path) if log_path.is_file() else None,
            "launch_utc": launches[i].get("utc"), "finish_utc": finish.get("utc"),
            "log": launches[i].get("log"),
        })
        if (i + 1) % 25 == 0:
            print(f"validated {i+1}/{len(plan_rows)}", file=sys.stderr, flush=True)

    if len(all_conditions) != 67 or any(len(new_attempts[k]) and sum(new_attempts[k].values()) != 5
                                        for k in all_conditions):
        raise SystemExit("The result map does not contain exactly five planned seeds per frozen condition")
    metric_names = sorted({k for runs in new_valid.values() for r in runs for k in r["metrics"]})
    pooled_metric_names = sorted({k for store in (original_valid, new_valid)
                                  for runs in store.values() for r in runs for k in r["metrics"]})

    condition_rows, pooled_rows = [], []
    for key, cond in sorted(all_conditions.items()):
        new_runs = new_valid.get(key, [])
        original_runs = original_valid.get(key, [])
        new_attempt_count = sum(new_attempts[key].values())
        if new_attempt_count != 5:
            raise SystemExit(f"Expected five new-seed outcomes for condition {cond}")
        new_record = {
            "condition": cond, "planned_jobs": 5, "validated_seeds": len(new_runs),
            "seeds": sorted(r["seed"] for r in new_runs),
            "attempt_status_counts": dict(sorted(new_attempts[key].items())),
        }
        for metric in metric_names:
            vals = [r["metrics"].get(metric) for r in new_runs]
            vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
            mean, sd, median = summarize(vals)
            new_record[metric + "_mean"] = mean
            new_record[metric + "_sd"] = sd
            new_record[metric + "_median"] = median
            new_record[metric + "_n"] = len(vals)
        condition_rows.append(new_record)

        pooled_runs = original_runs + new_runs
        seeds = [r["seed"] for r in pooled_runs]
        if len(seeds) != len(set(seeds)):
            raise SystemExit(f"Original and supplemental cohorts have overlapping condition-seed rows: {cond}")
        pooled = {
            "condition": cond,
            "original_planned_attempts": sum(original_attempts[key].values()),
            "original_validated_seeds": len(original_runs),
            "original_seed_status_counts": dict(sorted(original_attempts[key].items())),
            "supplemental_planned_jobs": 5,
            "supplemental_validated_jobs": len(new_runs),
            "supplemental_seed_status_counts": dict(sorted(new_attempts[key].items())),
            "pooled_unique_validated_seeds": len(pooled_runs),
            "original_seeds": sorted(r["seed"] for r in original_runs),
            "supplemental_seeds": sorted(r["seed"] for r in new_runs),
        }
        for metric in pooled_metric_names:
            vals = [r["metrics"].get(metric) for r in pooled_runs]
            vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
            mean, sd, median = summarize(vals)
            pooled[metric + "_mean"] = mean
            pooled[metric + "_sd"] = sd
            pooled[metric + "_median"] = median
            pooled[metric + "_n"] = len(vals)
        pooled_rows.append(pooled)

    output.mkdir(parents=True)
    write_csv(output / "run_level.csv", run_rows)
    write_csv(output / "condition_summary.csv", condition_rows)
    write_csv(output / "pooled_condition_summary.csv", pooled_rows)
    write_csv(output / "failures.csv", [r for r in run_rows if r["status"] != "completed_validated"])
    source = source_fingerprint()
    prior_valid = prior.get("validated_condition_seed_count", 0)
    analysis = [
        "# Track A supplemental seed expansion: analysis", "",
        "This is a descriptive original-source BGD cohort across all 67 frozen Track A conditions, using training seeds 9711-9715. It preserves and supplements the original 360-slot roster; it does not replace failures. It is not detector calibration, a VG-BGD comparison, or confirmatory evidence for a proposal hypothesis.", "",
        f"- Supplemental jobs: {len(plan_rows)}; validated: {status_counts['completed_validated']}; other terminal outcomes: {len(plan_rows)-status_counts['completed_validated']}",
        f"- Conditions with five validated supplemental seeds: {sum(r['validated_seeds'] == 5 for r in condition_rows)} / 67",
        f"- Original validated condition-seed records: {prior_valid}; v6 report manifest SHA-256: `{prior_manifest_hash}`",
        f"- Pooled validated condition-seed records: {sum(r['pooled_unique_validated_seeds'] for r in pooled_rows)}",
        f"- Current source fingerprint: `{source}`", "",
        "`condition_summary.csv` reports the supplemental cohort separately. `pooled_condition_summary.csv` combines one provenance-validated trajectory per condition and seed from Track A v6 with every valid supplemental trajectory; original and supplemental failure denominators remain separate in the same rows. `run_level.csv` covers all supplemental attempts and `failures.csv` retains all nonvalidated outcomes.", "",
        "Each run is the unit of replication. Minibatches and evaluator observations are not treated as independent samples; no p-values or method-superiority claims are produced. The failed B128 calibration gate remains in force; these BGD-only results do not authorize the proposal's gated primary or H4 stages.", "",
    ]
    (output / "analysis.md").write_text("\n".join(analysis), encoding="utf-8")
    artifacts = {}
    names = ("analysis.md", "run_level.csv", "condition_summary.csv", "pooled_condition_summary.csv", "failures.csv")
    for name in names:
        p = output / name
        artifacts[name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    manifest = {
        "schema": "track-a-supplemental-seed-expansion-analysis-v2",
        "classification": "descriptive original-source BGD only",
        "planned_jobs": len(plan_rows), "validated_jobs": status_counts["completed_validated"],
        "status_counts": dict(sorted(status_counts.items())),
        "conditions_with_five_valid_supplemental_seeds": sum(r["validated_seeds"] == 5 for r in condition_rows),
        "pooled_unique_validated_condition_seed_records": sum(r["pooled_unique_validated_seeds"] for r in pooled_rows),
        "plan_sha256": sha(plan_path), "events_sha256": sha(event_path),
        "source_fingerprint": source, "prior_track_a_v6_manifest_sha256": prior_manifest_hash,
        "data_receipt_sha256": sha(ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_data.json"),
        "schedule_receipt_sha256": sha(ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_schedules.json"),
        "scheduler_manifest_sha256": sha(ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_scheduler_manifest.json"),
        "scheduler_script_sha256": sha(ROOT / "scripts/research_recovery/run_track_a_seed_expansion_vram_scheduler_20261127.py"),
        "analysis_script_sha256": sha(Path(__file__).resolve()),
        "validation": "read_plan() checked job digests; validate_run() independently checked each zero-exit output",
        "artifacts": artifacts,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.relative_to(ROOT)), "planned": len(plan_rows),
                      "validated": status_counts["completed_validated"], "status_counts": dict(status_counts),
                      "conditions_with_five_valid": manifest["conditions_with_five_valid_supplemental_seeds"],
                      "pooled_unique_validated_records": manifest["pooled_unique_validated_condition_seed_records"]}, indent=2))


if __name__ == "__main__":
    main()
