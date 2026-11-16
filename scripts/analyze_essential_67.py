#!/usr/bin/env python3
"""Validate and summarize every finished run of the exploratory 67-job campaign.

Creates descriptive CSV and figures only. Never calculates invalid one-seed
confidence intervals, treats batches as replicates, or silently drops failures.
"""
from __future__ import annotations
import csv
from pathlib import Path
import json
import hashlib

from essential_67 import OUT, BATCH, catalog, plan

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked_summary(job):
    directory = OUT / "runs" / job.id
    if job.kind == "vbs":
        from drift_aware_bgd.vbs_experiment import validate_vbs_experiment
        verdict = validate_vbs_experiment(directory, replay_heldout=False)
        if not verdict.get("valid", False):
            raise RuntimeError(f"VBS {job.id} invalid: {verdict}")
        manifest = json.loads((directory / "vbs_manifest.json").read_text())
        summary_file = directory / "vbs_summary.json"
    else:
        from drift_aware_bgd.experiments import validate_run
        verdict = validate_run(directory)
        if not verdict.get("valid", False):
            raise RuntimeError(f"Scientific run {job.id} invalid: {verdict.get('problems')}")
        manifest = json.loads((directory / "manifest.json").read_text())
        summary_file = directory / "summary.json"
    summary = json.loads(summary_file.read_text())
    if manifest["config"]["stream"]["batch_size"] != BATCH:
        raise AssertionError(f"Non-B512 actual experiment: {job.id}")
    if summary.get("status") != "completed":
        raise AssertionError(f"Incomplete experimental result: {job.id}")
    return summary, digest(summary_file), manifest

def compact(job, summary, summary_hash, manifest):
    retention = summary.get("retention") or {}
    detection = summary.get("detection") or {}
    posterior = summary.get("posterior") or {}
    config = manifest["config"]
    return {
        "job": job.id, "group": job.group, "question": job.question,
        "rate": job.rate, "dataset": job.dataset, "scenario": job.scenario,
        "method": job.method,
        "actual_method": config.get("diffusion", {}).get("mode", "external"),
        "detector": config.get("detector", {}).get("mode", "external"),
        "batch_size": config["stream"]["batch_size"],
        "steps": config["stream"]["total_steps"],
        "optimizer": config.get("bgd", {}).get("optimizer", "neural_vbs"),
        "mean_prequential_nll": summary.get("mean_prequential_nll"),
        "mean_prequential_accuracy": summary.get("mean_prequential_accuracy"),
        "mean_retention_auc": retention.get("mean_retention_auc"),
        "final_mean_accuracy": retention.get("final_mean_accuracy"),
        "final_forgetting": retention.get("mean_final_forgetting"),
        "false_alarms_per_1000_batches": detection.get("false_alarms_per_1000_batches"),
        "detection_recall": detection.get("recall"),
        "mean_posterior_variance": posterior.get("mean_posterior_variance"),
        "cumulative_diffusion": posterior.get("cumulative_diffusion"),
        "wall_seconds": summary.get("wall_seconds"),
        "training_backwards": summary.get("training_backwards"),
        "peak_cuda_allocated_bytes": summary.get("peak_cuda_allocated_bytes"),
        "summary_sha256": summary_hash,
    }

def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot publish empty results")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def plot_primary(core, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ("none", "proposal_constant", "proposal_global",
               "proposal_selective")
    rates = (0, 50, 200, 800, 3200)
    for field, ylabel, filename in (
        ("mean_prequential_nll", "Prequential negative log likelihood", "primary_nll"),
        ("mean_retention_auc", "Historical retention AUC", "primary_retention_auc"),
    ):
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        for method in methods:
            indexed = {row["rate"]: row[field] for row in core
                       if row["method"] == method}
            if set(indexed) != set(rates) or any(indexed[r] is None for r in rates):
                raise RuntimeError(f"Missing primary {field} for {method}")
            ax.plot(range(len(rates)), [indexed[r] for r in rates],
                    marker="o", label=method)
        ax.set_xticks(range(len(rates)), [str(r) for r in rates])
        ax.set_xlabel("Transition duration R (minibatch updates)")
        ax.set_ylabel(ylabel)
        ax.set_title("Exploratory B512, one realization; no uncertainty intervals")
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / (filename + ".png"), dpi=180)
        fig.savefig(folder / (filename + ".svg"))
        plt.close(fig)

def main():
    plan()  # Enforce the immutable catalog identity.
    analysis = OUT / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    jobs = catalog()
    rows = []
    for job in jobs:
        summary, sha, manifest = checked_summary(job)
        rows.append(compact(job, summary, sha, manifest))
    if len(rows) != 67:
        raise AssertionError("Cannot summarize an incomplete 67-job study")
    core = [row for row in rows if row["group"] == "primary"]
    if len(core) != 20:
        raise AssertionError("Primary four-method-by-five-rate plan incomplete")
    write_csv(analysis / "all_67_validated.csv", rows)
    write_csv(analysis / "primary_20.csv", core)
    baseline = {r["rate"]: r for r in core if r["method"] == "none"}
    comparisons = []
    for row in core:
        if row["method"] == "none":
            continue
        control = baseline[row["rate"]]
        for key in ("mean_prequential_nll", "mean_retention_auc"):
            if row[key] is None or control[key] is None:
                raise RuntimeError(f"Missing primary endpoint {key} for {row['job']}")
        comparisons.append({
            "rate": row["rate"], "method": row["method"],
            "delta_nll_vs_bgd": row["mean_prequential_nll"] -
                                control["mean_prequential_nll"],
            "delta_retention_auc_vs_bgd": row["mean_retention_auc"] -
                                          control["mean_retention_auc"],
            "interpretation": "Single paired environment; descriptive, NOT a statistical test",
        })
    if len(comparisons) != 15:
        raise AssertionError("Missing primary treatment-versus-control comparisons")
    write_csv(analysis / "primary_paired_deltas.csv", comparisons)
    plot_primary(core, analysis)
    report = {
        "status": "all_67_verified_descriptive_only",
        "n_jobs": 67, "n_primary": 20,
        "batch_size": BATCH, "n_research_replicates": 1,
        "statistical_claims_supported": False,
        "note": "No replicate-level confidence intervals or significance inference. "
                "FOO-VB/VBS and cross-dataset studies are feasibility, not comparable VG-BGD.",
        "catalog_sha256": json.loads((OUT/"plan.json").read_text())["catalog_sha256"],
        "artifacts": ["all_67_validated.csv", "primary_20.csv",
                      "primary_paired_deltas.csv", "primary_nll.png",
                      "primary_retention_auc.png"],
    }
    (analysis / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
