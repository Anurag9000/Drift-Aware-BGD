#!/usr/bin/env python3
"""Trace-only plots for the 12 primary B512 v5 runs; no model replay."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/anurag24092/Projects/Drift-Aware-BGD")
RUNS = REPO / "results/bc_fresh_b512_original_sum_v5_stable_mean/runs"
METRICS = REPO / "results/research_recovery/independently_recomputed_metrics.csv"
OUT = REPO / "results/research_recovery/v5_trace_figures_20261124_v2"
REV = "6779b37 / source fingerprint 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa"
METHODS = {
    "none": "Original BGD",
    "proposal_constant": "Constant Q",
    "proposal_global": "Global VG-BGD",
    "proposal_selective": "Selective VG-BGD",
}
COLORS = {
    "none": "#333333",
    "proposal_constant": "#1f77b4",
    "proposal_global": "#ff7f0e",
    "proposal_selective": "#2ca02c",
}
RATES = (0, 200, 3200)

def read_jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]

def run_dir(rate, method):
    return RUNS / f"primary_R{rate}_{method}"

def require_inputs():
    expected = [run_dir(r, m) for r in RATES for m in METHODS]
    missing = [str(p) for p in expected if not (p / "prequential.jsonl").is_file() or not (p / "evaluations.jsonl").is_file()]
    if missing:
        raise SystemExit("missing required primary traces: " + ", ".join(missing))
    if not METRICS.is_file():
        raise SystemExit(f"missing independently recomputed metrics: {METRICS}")
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {OUT}")
    OUT.mkdir(parents=True)

def plot_prequential():
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex="col")
    for i, rate in enumerate(RATES):
        for method in METHODS:
            rows = read_jsonl(run_dir(rate, method) / "prequential.jsonl")
            x = [r["step"] for r in rows]
            axes[i, 0].plot(x, [r["prequential_nll"] for r in rows], lw=1.1, alpha=.9, color=COLORS[method], label=METHODS[method])
            axes[i, 1].plot(x, [r["prequential_accuracy"] for r in rows], lw=1.1, alpha=.9, color=COLORS[method], label=METHODS[method])
        axes[i, 0].set_ylabel(f"R={rate}\nPrequential NLL")
        axes[i, 1].set_ylabel(f"R={rate}\nPrequential accuracy")
        axes[i, 0].grid(alpha=.25); axes[i, 1].grid(alpha=.25)
    axes[-1, 0].set_xlabel("Training minibatch")
    axes[-1, 1].set_xlabel("Training minibatch")
    axes[0, 0].set_title("Pre-update predictive NLL")
    axes[0, 1].set_title("Pre-update accuracy")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("B512 v5 primary traces (one seed; trace-only; no checkpoint replay)\n" + REV, fontsize=10)
    fig.tight_layout()
    path = OUT / "prequential_nll_accuracy.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_domain_trajectories():
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
    for i, rate in enumerate(RATES):
        for method in METHODS:
            rows = read_jsonl(run_dir(rate, method) / "evaluations.jsonl")
            steps = [r["step"] for r in rows]
            values = np.asarray([r["accuracies"] for r in rows], dtype=float)
            for domain in range(values.shape[1]):
                axes[i].plot(steps, values[:, domain], color=COLORS[method], alpha=.28 + .12 * (domain % 3), lw=.8)
            axes[i].plot([], [], color=COLORS[method], lw=2, label=METHODS[method])
        axes[i].set_ylabel(f"R={rate}\nDomain accuracy")
        axes[i].set_ylim(0, 1); axes[i].grid(alpha=.25)
        axes[i].legend(fontsize=8, ncol=4)
    axes[-1].set_xlabel("Training minibatch; faint curves are five evaluator domains")
    fig.suptitle("Per-domain accuracy trajectories; color identifies method\n" + REV, fontsize=10)
    fig.tight_layout()
    path = OUT / "per_domain_accuracy.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_detector_q():
    fig, axes = plt.subplots(3, 6, figsize=(25, 12), sharex=True)
    fields = [
        ("persistent", "CUSUM persistence"),
        ("volatility", "Detector volatility"),
        ("posterior_kl", "Posterior KL per parameter"),
        ("gradient_conflict", "Gradient conflict"),
        ("added_variance_mean", "Mean injected Q"),
    ]
    for i, rate in enumerate(RATES):
        for method in METHODS:
            rows = read_jsonl(run_dir(rate, method) / "prequential.jsonl")
            x = np.asarray([r["step"] for r in rows])
            for j, (field, ylabel) in enumerate(fields):
                y = np.asarray([np.nan if r.get(field) is None else r[field] for r in rows], dtype=float)
                axes[i, j].plot(x, y, color=COLORS[method], lw=.9, alpha=.9, label=METHODS[method])
            q = np.asarray([0.0 if r.get("added_variance_mean") is None else r["added_variance_mean"] for r in rows], dtype=float)
            axes[i, 5].plot(x, np.cumsum(q), color=COLORS[method], lw=1.0, label=METHODS[method])
        for j, (_, ylabel) in enumerate(fields):
            axes[i, j].set_ylabel(f"R={rate}\n{ylabel}")
            axes[i, j].grid(alpha=.25)
        axes[i, 2].set_yscale("symlog", linthresh=1e-6)
        axes[i, 5].set_ylabel(f"R={rate}\nCumulative mean Q")
        axes[i, 5].grid(alpha=.25)
    for j, title in enumerate([x[1] for x in fields] + ["Cumulative mean Q"]):
        axes[0, j].set_title(title)
        axes[-1, j].set_xlabel("Training minibatch")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Detector, posterior, gradient, and process-variance traces (nulls remain gaps)\n" + REV, fontsize=10)
    fig.tight_layout()
    path = OUT / "detector_q_trajectories.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path

def plot_pareto():
    with METRICS.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["name"].startswith("primary_R")]
    fig, ax = plt.subplots(figsize=(9, 7))
    for rate in RATES:
        for r in rows:
            if int(r["rate"]) != rate:
                continue
            method = r["method"]
            ax.scatter(float(r["nll"]), float(r["retention_auc"]), color=COLORS.get(method, "#777777"), marker={0:"o",200:"s",3200:"^"}[rate], s=85)
            ax.annotate(f"R={rate}", (float(r["nll"]), float(r["retention_auc"])), xytext=(4, 3), textcoords="offset points", fontsize=7)
    for method, label in METHODS.items():
        ax.scatter([], [], color=COLORS[method], label=label)
    for rate, marker in {0:"o",200:"s",3200:"^"}.items():
        ax.scatter([], [], color="#777777", marker=marker, label=f"R={rate}")
    ax.set_xlabel("Mean prequential NLL (lower is better)")
    ax.set_ylabel("Historical retention AUC (higher is better)")
    ax.set_title("One-seed B512 v5 adaptation-retention comparisons\n" + REV)
    ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2)
    path = OUT / "adaptation_retention_pareto.png"
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    return path

def main():
    require_inputs()
    paths = [plot_prequential(), plot_domain_trajectories(), plot_detector_q(), plot_pareto()]
    input_paths = [METRICS]
    for rate in RATES:
        for method in METHODS:
            input_paths.extend([run_dir(rate, method) / "prequential.jsonl", run_dir(rate, method) / "evaluations.jsonl"])
    manifest = {
        "schema": "drift-aware-bgd-trace-figure-manifest-v1",
        "classification": "descriptive trace-only figures; one seed; no final checkpoint replay",
        "repository_revision": REV,
        "inputs": [{"path": str(p.relative_to(REPO)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in input_paths],
        "figures": [str(p.relative_to(REPO)) for p in paths],
        "limits": ["B512 v5 is not the proposal B128 factorial", "primary checkpoints are absent", "scalar trace summaries do not support parameterwise Q attribution"]
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()

