import csv
import hashlib
import itertools
import json
import math
import os
import statistics
import time
from pathlib import Path

ROOT = Path(".")
PLAN = ROOT / "results/research_recovery/preprimary_gaussian_sanity_20261127.jsonl"
EVENTS = ROOT / "results/research_recovery/gaussian_vram_scheduler_events_20261127.jsonl"
VALIDATION = ROOT / "results/research_recovery/preprimary_gaussian_integrity_100_20261127.json"
OUT = ROOT / "results/research_recovery/preprimary_gaussian_analysis_20261127_v2"

if OUT.exists() and (OUT / "manifest.json").exists():
    raise SystemExit("refusing to overwrite existing completed analysis directory: " + str(OUT))
plan = [json.loads(line) for line in PLAN.read_text().splitlines() if line.strip()]
events = [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]
validation = json.loads(VALIDATION.read_text())
if len(plan) != 100 or validation.get("validated_count") != 100 or validation.get("failure_count") != 0:
    raise SystemExit("100-run integrity receipt is absent or failed")
if validation.get("plan_sha256") != hashlib.sha256(PLAN.read_bytes()).hexdigest():
    raise SystemExit("validation receipt does not attest current plan")
terminal = [item for item in events if item.get("action") == "terminal"]
if len(terminal) != 1 or terminal[0].get("finished") != 100 or terminal[0].get("halt_reason") is not None or terminal[0].get("queue_left") != 0:
    raise SystemExit("scheduler terminal evidence does not attest 100 clean finishes")

valid_by_index = {item["index"]: item for item in validation["records"]}
if set(valid_by_index) != set(range(100)) or any(not item.get("valid") or not item.get("source_code_matches_current") or item.get("returncode") != 0 for item in valid_by_index.values()):
    raise SystemExit("one or more records fail the source/trace/checkpoint audit")

rows = []
for index, job in enumerate(plan):
    config = job["config"]
    stream = config["stream"]
    output = Path(config["output_dir"])
    summary = json.loads((output / "summary.json").read_text())
    exposure = summary.get("exposure_accounting", {})
    per_domain = exposure.get("per_domain", {})
    counts = {str(k): int(v.get("draws", 0)) for k, v in per_domain.items()}
    expected_per_domain = int(config["stream"]["total_steps"]) * int(config["stream"]["batch_size"]) // max(1, int(stream.get("num_domains", 1)))
    max_exposure_deviation = max((abs(value - expected_per_domain) for value in counts.values()), default=None)
    retention = summary.get("retention", {})
    detection = summary.get("detection", {})
    tracking = summary.get("gaussian_population_rate_tracking", {})
    diagnostics = summary.get("gaussian_population_rate_diagnostics", {})
    record = {
        "index": index,
        "job_id": job.get("job_id"),
        "scenario": stream.get("scenario"),
        "output_dir": str(output),
        "seed": int(config.get("seed", stream.get("training_seed", -1))),
        "transition_steps": int(stream.get("transition_steps", 0)),
        "gaussian_shift_scale": float(stream.get("gaussian_shift_scale", 0.0)),
        "stationary_noise_std": float(stream.get("stationary_noise_std", 0.0)),
        "total_steps": int(stream.get("total_steps", 0)),
        "batch_size": int(stream.get("batch_size", 0)),
        "optimizer": config.get("bgd", {}).get("optimizer"),
        "gradient_reduction": config.get("bgd", {}).get("gradient_reduction"),
        "diffusion_mode": config.get("diffusion", {}).get("mode"),
        "completed_steps": int(summary.get("completed_steps", summary.get("total_steps", 0))),
        "mean_prequential_nll": summary.get("mean_prequential_nll"),
        "mean_prequential_accuracy": summary.get("mean_prequential_accuracy"),
        "mean_prequential_brier": summary.get("mean_prequential_brier"),
        "final_mean_accuracy": retention.get("final_mean_accuracy"),
        "mean_retention_auc": retention.get("mean_retention_auc"),
        "mean_final_forgetting": retention.get("mean_final_forgetting"),
        "mean_max_forgetting": retention.get("mean_max_forgetting"),
        "mean_bwt": retention.get("mean_bwt"),
        "final_mean_brier": summary.get("final_mean_brier"),
        "final_mean_ece": summary.get("final_mean_ece"),
        "detection_alarm_count": detection.get("alarm_count"),
        "false_alarms_per_1000_batches": detection.get("false_alarms_per_1000_batches"),
        "stable_false_alarm_count": summary.get("stable_false_alarms", {}).get("alarms_during_stable_steps"),
        "stable_false_alarms_per_1000": summary.get("stable_false_alarms", {}).get("stable_false_alarms_per_1000"),
        "stable_steps": summary.get("stable_false_alarms", {}).get("stable_steps"),
        "population_rate_correlation": tracking.get("rate_correlation"),
        "population_rate_spearman": tracking.get("rate_spearman"),
        "rate_tracking_status": tracking.get("status"),
        "rate_change_average_precision": diagnostics.get("average_precision"),
        "rate_change_truth_updates": diagnostics.get("positive_truth_updates"),
        "rate_change_proxy_mean": diagnostics.get("positive_proxy_mean"),
        "total_draws": exposure.get("total_draws"),
        "unique_base_examples": exposure.get("unique_base_examples"),
        "base_example_reuse_fraction": exposure.get("base_example_reuse_fraction"),
        "per_domain_draws_json": json.dumps(counts, sort_keys=True, separators=(",", ":")),
        "expected_per_domain_draws": expected_per_domain,
        "max_per_domain_exposure_deviation": max_exposure_deviation,
        "wall_seconds": summary.get("wall_seconds"),
        "code_fingerprint": summary.get("code_fingerprint"),
        "scientific_condition_id": summary.get("scientific_condition_id"),
        "stochastic_run_id": summary.get("stochastic_run_id"),
    }
    rows.append(record)

# Check the registered design represented by the 100-row plan before summarizing it.
balanced = [row for row in rows if row["scenario"] == "balanced"]
noise = [row for row in rows if row["scenario"] == "stationary_noise"]
chunks = [row for row in rows if row["scenario"] == "stationary_chunks"]
if (len(balanced), len(noise), len(chunks)) != (80, 15, 5):
    raise SystemExit("plan scenario counts differ from expected 80/15/5 design")
if any(row["optimizer"] != "bgd" or row["gradient_reduction"] != "sum" or row["diffusion_mode"] != "none" or row["batch_size"] != 128 or row["total_steps"] != 20000 or row["completed_steps"] != 20000 for row in rows):
    raise SystemExit("run configuration or completed-step invariant failed")
if any(row["max_per_domain_exposure_deviation"] != 0 for row in balanced):
    raise SystemExit("balanced study has a realized per-domain exposure deviation")

METRICS = [
    "mean_prequential_nll", "mean_prequential_accuracy", "mean_prequential_brier",
    "mean_retention_auc", "final_mean_accuracy", "mean_final_forgetting",
    "mean_max_forgetting", "mean_bwt", "final_mean_brier", "final_mean_ece",
    "detection_alarm_count", "stable_false_alarm_count", "stable_false_alarms_per_1000",
    "population_rate_correlation", "population_rate_spearman", "rate_change_average_precision",
]
PRIMARY_METRICS = ["mean_prequential_nll", "mean_retention_auc", "mean_final_forgetting", "final_mean_accuracy"]


def qtile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    return values[low] + (values[high] - values[low]) * (pos - low)


def bootstrap_mean_ci(values):
    values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    n = len(values)
    if not n:
        return (None, None)
    if n > 8:
        return (None, None)
    sample_means = []
    for indices in itertools.product(range(n), repeat=n):
        sample_means.append(sum(values[index] for index in indices) / n)
    return (qtile(sample_means, 0.025), qtile(sample_means, 0.975))


def summarize(group, group_fields):
    result = dict(group_fields)
    result["n_runs"] = len(group)
    seeds = sorted(row["seed"] for row in group)
    result["seeds"] = json.dumps(seeds, separators=(",", ":"))
    for metric in METRICS:
        values = [row.get(metric) for row in group]
        values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
        result[metric + "_mean"] = statistics.mean(values) if values else None
        result[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        result[metric + "_min"] = min(values) if values else None
        result[metric + "_max"] = max(values) if values else None
        low, high = bootstrap_mean_ci(values)
        result[metric + "_bootstrap95_low"] = low
        result[metric + "_bootstrap95_high"] = high
    return result


def write_csv(path, records):
    if not records:
        path.write_text("")
        return
    columns = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

condition_groups = {}
for row in balanced:
    key = (row["transition_steps"], row["gaussian_shift_scale"])
    condition_groups.setdefault(key, []).append(row)
condition_summaries = [
    summarize(group, {"scenario": "balanced", "transition_steps": key[0], "gaussian_shift_scale": key[1]})
    for key, group in sorted(condition_groups.items())
]
if len(condition_summaries) != 16 or any(row["n_runs"] != 5 for row in condition_summaries):
    raise SystemExit("balanced grid is not 16 conditions with five seeds each")

# Paired seed-level contrasts; these are descriptive, not confirmatory tests.
contrasts = []
def add_contrast(kind, metric, fields, control, treatment):
    left = {row["seed"]: row.get(metric) for row in control}
    right = {row["seed"]: row.get(metric) for row in treatment}
    seeds = sorted(set(left) & set(right))
    diffs = [float(right[seed]) - float(left[seed]) for seed in seeds if left[seed] is not None and right[seed] is not None]
    low, high = bootstrap_mean_ci(diffs)
    contrasts.append({
        "contrast_kind": kind,
        "outcome": metric,
        "n_paired_seeds": len(diffs),
        "mean_treatment_minus_control": statistics.mean(diffs) if diffs else None,
        "median_treatment_minus_control": statistics.median(diffs) if diffs else None,
        "bootstrap95_low": low,
        "bootstrap95_high": high,
        "seed_differences_json": json.dumps({str(seed): right[seed] - left[seed] for seed in seeds if left[seed] is not None and right[seed] is not None}, sort_keys=True, separators=(",", ":")),
        **fields,
    })

for magnitude in sorted({row["gaussian_shift_scale"] for row in balanced}):
    control = [row for row in balanced if row["transition_steps"] == 0 and row["gaussian_shift_scale"] == magnitude]
    for transition in sorted({row["transition_steps"] for row in balanced if row["transition_steps"] != 0}):
        treatment = [row for row in balanced if row["transition_steps"] == transition and row["gaussian_shift_scale"] == magnitude]
        for metric in PRIMARY_METRICS:
            add_contrast("transition_vs_abrupt", metric, {"gaussian_shift_scale": magnitude, "control_transition_steps": 0, "treatment_transition_steps": transition}, control, treatment)
for transition in sorted({row["transition_steps"] for row in balanced}):
    control = [row for row in balanced if row["transition_steps"] == transition and row["gaussian_shift_scale"] == 0.5]
    for magnitude in sorted({row["gaussian_shift_scale"] for row in balanced if row["gaussian_shift_scale"] != 0.5}):
        treatment = [row for row in balanced if row["transition_steps"] == transition and row["gaussian_shift_scale"] == magnitude]
        for metric in PRIMARY_METRICS:
            add_contrast("magnitude_vs_0.5", metric, {"transition_steps": transition, "control_shift_scale": 0.5, "treatment_shift_scale": magnitude}, control, treatment)

negative_summaries = []
for level in sorted({row["stationary_noise_std"] for row in noise}):
    group = [row for row in noise if row["stationary_noise_std"] == level]
    negative_summaries.append(summarize(group, {"scenario": "stationary_noise", "stationary_noise_std": level, "transition_steps": 0}))
negative_summaries.append(summarize(chunks, {"scenario": "stationary_chunks", "stationary_noise_std": 0.0, "transition_steps": 0}))

OUT.mkdir(parents=True, exist_ok=True)
write_csv(OUT / "run_level.csv", rows)
write_csv(OUT / "balanced_condition_summary.csv", condition_summaries)
write_csv(OUT / "paired_seed_contrasts.csv", contrasts)
write_csv(OUT / "stationary_negative_control_summary.csv", negative_summaries)

# Compact human-readable results; the CSVs retain every seed-level value.
noise_alarms = sum(int(row.get("stable_false_alarm_count") or 0) for row in noise)
noise_stable = sum(int(row.get("stable_steps") or 0) for row in noise)
chunk_alarms = sum(int(row.get("stable_false_alarm_count") or 0) for row in chunks)
chunk_stable = sum(int(row.get("stable_steps") or 0) for row in chunks)
noise_weighted_rate = 1000.0 * noise_alarms / noise_stable if noise_stable else None
chunk_weighted_rate = 1000.0 * chunk_alarms / chunk_stable if chunk_stable else None
balanced_exposure_max = max((row["max_per_domain_exposure_deviation"] for row in balanced), default=None)
mean_wall = statistics.mean(float(row["wall_seconds"]) for row in rows if row.get("wall_seconds") is not None)
condition_lines = ["| R steps | shift scale | n | mean NLL | mean retention AUC | final forgetting | final accuracy |", "|---:|---:|---:|---:|---:|---:|---:|"]
for row in condition_summaries:
    condition_lines.append("| {transition_steps} | {gaussian_shift_scale:g} | {n_runs} | {mean_prequential_nll_mean:.5f} | {mean_retention_auc_mean:.5f} | {mean_final_forgetting_mean:.5f} | {final_mean_accuracy_mean:.5f} |".format(**row))
def format_metric(value):
    return "NA" if value is None else "{:.5f}".format(float(value))

noise_lines = ["| Control | setting | n | mean NLL | retention AUC | stable false alarms / 1,000 |", "|---|---:|---:|---:|---:|---:|"]
for row in negative_summaries:
    setting = row["stationary_noise_std"] if row["scenario"] == "stationary_noise" else "chunk1000"
    label = row["scenario"]
    rate = row.get("stable_false_alarms_per_1000_mean")
    noise_lines.append("| {} | {} | {} | {} | {} | {} |".format(label, setting, row["n_runs"], format_metric(row["mean_prequential_nll_mean"]), format_metric(row["mean_retention_auc_mean"]), format_metric(rate)))

def descriptive_mean(group, metric):
    values = [float(row[metric]) for row in group if row.get(metric) is not None]
    return statistics.mean(values) if values else None

magnitude_lines = ["| shift scale | runs across rates | mean NLL | retention AUC | final forgetting |", "|---:|---:|---:|---:|---:|"]
for magnitude in sorted({row["gaussian_shift_scale"] for row in balanced}):
    group = [row for row in balanced if row["gaussian_shift_scale"] == magnitude]
    magnitude_lines.append("| {} | {} | {:.5f} | {:.5f} | {:.5f} |".format(magnitude, len(group), descriptive_mean(group, "mean_prequential_nll"), descriptive_mean(group, "mean_retention_auc"), descriptive_mean(group, "mean_final_forgetting")))
transition_lines = ["| R steps | runs across magnitudes | mean NLL | retention AUC | final forgetting |", "|---:|---:|---:|---:|---:|"]
for transition in sorted({row["transition_steps"] for row in balanced}):
    group = [row for row in balanced if row["transition_steps"] == transition]
    transition_lines.append("| {} | {} | {:.5f} | {:.5f} | {:.5f} |".format(transition, len(group), descriptive_mean(group, "mean_prequential_nll"), descriptive_mean(group, "mean_retention_auc"), descriptive_mean(group, "mean_final_forgetting")))
balanced_stable_steps = sum(int(row.get("stable_steps") or 0) for row in balanced)
balanced_stable_alarms = sum(int(row.get("stable_false_alarm_count") or 0) for row in balanced)
balanced_stable_rate = 1000.0 * balanced_stable_alarms / balanced_stable_steps if balanced_stable_steps else None
corr_values = [float(row["population_rate_correlation"]) for row in balanced if row.get("population_rate_correlation") is not None]
spearman_values = [float(row["population_rate_spearman"]) for row in balanced if row.get("population_rate_spearman") is not None]
ap_values = [float(row["rate_change_average_precision"]) for row in balanced if row.get("rate_change_average_precision") is not None]
rate_diagnostics_text = "Across the 80 balanced runs, evaluator-only population-rate Pearson correlation had median {:.5f} and range [{:.5f}, {:.5f}]; Spearman correlation median was {:.5f}. Rate-change average precision had median {:.5f}. These are exploratory diagnostics over run summaries, not validated online detection performance. The grid recorded {} alarm events and {} stable false alarms over {} stable updates (weighted {} per 1,000).".format(statistics.median(corr_values), min(corr_values), max(corr_values), statistics.median(spearman_values), statistics.median(ap_values), sum(int(row.get("detection_alarm_count") or 0) for row in balanced), balanced_stable_alarms, balanced_stable_steps, "NA" if balanced_stable_rate is None else "{:.5f}".format(balanced_stable_rate))

rate_values_text = ", ".join(str(value) for value in sorted({row["transition_steps"] for row in balanced}))
magnitude_values_text = ", ".join(str(value) for value in sorted({row["gaussian_shift_scale"] for row in balanced}))

report = """# Pre-primary Gaussian sanity study analysis

Generated from the completed 100-job plan and the full integrity receipt. This is a BGD-only, pre-primary sanity/identifiability analysis; it is not a VG-BGD comparison or confirmatory hypothesis test.

## Provenance and execution

- Plan: `{plan_path}` (SHA-256 `{plan_hash}`).
- Scheduler event ledger: `{event_path}` (SHA-256 `{event_hash}`).
- Full run integrity receipt: `{validation_path}` (SHA-256 `{validation_hash}`).
- Planned / terminal / zero-exit / fully validated runs: {planned} / {finished} / {zero_exit} / {validated}.
- Validation failures: {validation_failures}. All jobs: original BGD, summed-loss reduction, batch size 128, 20,000 updates, diffusion mode none.
- Design: {balanced_n} rate-by-magnitude runs at R={rate_values} and shift scales {magnitude_values} ({conditions} cells, five seeds each), {noise_n} stationary-noise controls, and {chunk_n} identical-distribution chunk controls. The proposal target also includes R=3200; this 100-run sanity plan does not include that setting.
- All balanced-grid runs had exactly {expected_domain_draws} examples per domain; maximum observed per-domain deviation was {max_exposure_deviation} examples.
- Mean recorded wall time per run: {mean_wall_seconds:.1f} seconds. The scheduler ran at measured-VRAM-admitted concurrency; see the event ledger for admission history.

## Interpretation limits

The independent unit is the training seed, with five seeds per cell. The analysis reports seed-level data, cell summaries, percentile bootstrap intervals, and paired seed-level differences. It does not treat minibatches as independent observations, compute confirmatory p-values, or claim the five-seed intervals settle the hypotheses. The bootstrap intervals are descriptive with only five resampling units. Detection and rate diagnostics use evaluator-only truth and remain exploratory. No VG-BGD, matched-Q, detector-calibration, or proposal primary-comparison result is present in this study.

## Balanced rate-by-magnitude grid

{condition_table}

## Descriptive response-surface summaries

These averages pool the five seed-level results over the other grid factor for compact description; they are not independent-cell tests.

Magnitude summaries:

{magnitude_table}

Transition summaries:

{transition_table}

{rate_diagnostics}

## Stationary negative controls

Across the 15 stationary-noise runs, {noise_alarms} stable false alarms occurred over {noise_stable} stable updates (weighted {noise_weighted_rate_text} per 1,000 updates). Across the five identical-distribution chunk runs, {chunk_alarms} stable false alarms occurred over {chunk_stable} stable updates (weighted {chunk_weighted_rate_text} per 1,000 updates).

{negative_table}

Retention AUC is unavailable for these stationary controls because only domain 0 was acquired and there are no historical domains to score. Accuracy on unseen domains is not a substitute for historical retention.

## Artifacts

- `run_level.csv`: all 100 run records and seed-level outcomes, including exposure counts, evaluator-only rate diagnostics, false alarms, retention, and provenance IDs.
- `balanced_condition_summary.csv`: 16 rate-by-magnitude cells with means, standard deviations, ranges, and descriptive seed-bootstrap intervals.
- `paired_seed_contrasts.csv`: paired comparisons for transition duration versus abrupt changes and magnitude versus shift scale 0.5, with seed-level deltas and descriptive bootstrap intervals.
- `stationary_negative_control_summary.csv`: separate summaries for each noise level and chunk control.
""".format(
    plan_path=str(PLAN), plan_hash=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
    event_path=str(EVENTS), event_hash=hashlib.sha256(EVENTS.read_bytes()).hexdigest(),
    validation_path=str(VALIDATION), validation_hash=hashlib.sha256(VALIDATION.read_bytes()).hexdigest(),
    planned=validation["planned_count"], finished=validation["finished_count"], zero_exit=validation["successful_exit_count"],
    validated=validation["validated_count"], validation_failures=validation["failure_count"], balanced_n=len(balanced),
    conditions=len(condition_summaries), noise_n=len(noise), chunk_n=len(chunks), expected_domain_draws=512000,
    max_exposure_deviation=balanced_exposure_max, mean_wall_seconds=mean_wall,
    condition_table=chr(10).join(condition_lines), rate_values=rate_values_text, magnitude_values=magnitude_values_text, magnitude_table=chr(10).join(magnitude_lines), transition_table=chr(10).join(transition_lines), rate_diagnostics=rate_diagnostics_text, noise_alarms=noise_alarms, noise_stable=noise_stable,
    noise_weighted_rate_text="NA" if noise_weighted_rate is None else "{:.5f}".format(noise_weighted_rate),
    chunk_alarms=chunk_alarms, chunk_stable=chunk_stable,
    chunk_weighted_rate_text="NA" if chunk_weighted_rate is None else "{:.5f}".format(chunk_weighted_rate),
    negative_table="\n".join(noise_lines),
)
(OUT / "analysis.md").write_text(report)

manifest = {
    "schema": "preprimary-gaussian-analysis-manifest-v1",
    "created_unix": time.time(),
    "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
    "event_sha256": hashlib.sha256(EVENTS.read_bytes()).hexdigest(),
    "validation_sha256": hashlib.sha256(VALIDATION.read_bytes()).hexdigest(),
    "planned_runs": len(plan),
    "validated_runs": validation["validated_count"],
    "balanced_grid_runs": len(balanced),
    "balanced_grid_cells": len(condition_summaries),
    "stationary_noise_runs": len(noise),
    "stationary_chunk_runs": len(chunks),
    "seed_count_per_balanced_cell": 5,
    "transition_steps_in_sanity_plan": sorted({row["transition_steps"] for row in balanced}),
    "gaussian_shift_scales_in_sanity_plan": sorted({row["gaussian_shift_scale"] for row in balanced}),
    "proposal_rate_3200_included": False,
    "analysis_scope": "descriptive BGD-only pre-primary sanity and identifiability; not VG-BGD comparison or confirmatory inference",
    "artifacts": {},
}
for path in sorted(OUT.iterdir()):
    if path.is_file():
        manifest["artifacts"][path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print("analysis_dir", OUT)
print("runs", len(rows), "balanced_cells", len(condition_summaries), "paired_contrasts", len(contrasts), "negative_controls", len(negative_summaries))
print("noise_false_alarm_rate_per_1000", noise_weighted_rate, "chunk_false_alarm_rate_per_1000", chunk_weighted_rate)
print("max_balanced_exposure_deviation", balanced_exposure_max)
print("validated", validation["validated_count"], "of", validation["planned_count"])
