#!/usr/bin/env python3
"""Additional descriptive diagnostics from frozen v5 traces; no replay."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/bc_fresh_b512_original_sum_v5_stable_mean/runs"
OUT = ROOT / "results/research_recovery/v5_trace_figures_20261127_additional_v3"
REV = "6779b37 / source fingerprint 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa"
RATES = (0, 200, 3200)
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


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_path(rate, method, name):
    return RUNS / f"primary_R{rate}_{method}" / name


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": h.hexdigest()}


def retention_auc_at(rows, reference_step, domain, through_step):
    points = [r for r in rows if reference_step <= r["step"] <= through_step]
    if len(points) < 2 or points[-1]["step"] == reference_step:
        return None
    area = sum((b["step"] - a["step"]) *
               (a["accuracies"][domain] + b["accuracies"][domain]) / 2
               for a, b in zip(points, points[1:]))
    return area / (points[-1]["step"] - reference_step)


def make_retention_auc():
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), sharex=True, sharey=True)
    for ri, rate in enumerate(RATES):
        for ci, method in enumerate(METHODS):
            ax = axes[ri, ci]
            summary = json.loads(run_path(rate, method, "summary.json").read_text())
            evaluations = read_jsonl(run_path(rate, method, "evaluations.jsonl"))
            historical = summary["retention"]["historical_domain_ids"]
            per_domain = {r["domain"]: r for r in summary["retention"]["per_domain"]}
            xs, ys = [], []
            for t in sorted({r["step"] for r in evaluations}):
                aucs = [retention_auc_at(evaluations, per_domain[d]["reference_step"], d, t)
                        for d in historical if t > per_domain[d]["reference_step"]]
                aucs = [x for x in aucs if x is not None]
                if aucs:
                    xs.append(t); ys.append(float(np.mean(aucs)))
            ax.plot(xs, ys, color=COLORS[method], lw=1.3)
            ax.set_title(f"R={rate} | {METHODS[method]}", fontsize=9)
            ax.grid(alpha=.25)
            if ci == 0: ax.set_ylabel("Mean post-acquisition retention AUC")
            if ri == 2: ax.set_xlabel("Training minibatch")
    fig.suptitle("Retention AUC trajectories reconstructed from evaluator snapshots (one seed per cell)\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "retention_auc_trajectories.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_final_forgetting():
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), sharey=True)
    for ri, rate in enumerate(RATES):
        for ci, method in enumerate(METHODS):
            ax = axes[ri, ci]
            summary = json.loads(run_path(rate, method, "summary.json").read_text())
            rows = [x for x in summary["retention"]["per_domain"] if x["status"] == "ok"]
            domains = [x["domain"] for x in rows]
            values = [x["final_forgetting"] for x in rows]
            ax.bar(domains, values, color=COLORS[method], alpha=.85)
            ax.set_title(f"R={rate} | {METHODS[method]}", fontsize=9)
            ax.set_xticks(domains); ax.grid(axis="y", alpha=.25)
            if ci == 0: ax.set_ylabel("Peak-after-acquisition minus final accuracy")
            if ri == 2: ax.set_xlabel("Evaluator domain")
    fig.suptitle("Final forgetting decomposition by domain (Eq. 20; one seed per cell)\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "final_forgetting_by_domain.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_posterior_quantiles():
    qs = ("plasticity_ratio_p01", "plasticity_ratio_p10", "plasticity_ratio_median",
          "plasticity_ratio_p90", "plasticity_ratio_p99")
    labels = ("1%", "10%", "50%", "90%", "99%")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, rate in zip(axes, RATES):
        x = np.arange(len(qs))
        for method in METHODS:
            summary = json.loads(run_path(rate, method, "summary.json").read_text())
            vals = [summary["posterior"][k] for k in qs]
            ax.plot(x, vals, marker="o", color=COLORS[method], label=METHODS[method])
        ax.set_xticks(x, labels); ax.set_title(f"R={rate}")
        ax.set_xlabel("Posterior standard deviation quantile")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Final posterior variance / initial variance")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Final posterior variance-ratio quantiles (one seed; not a time trajectory)\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "final_posterior_variance_ratio_quantiles.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_gate_saturation():
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fields = [
        ("gate_at_floor_fraction", "Fraction of parameters at gate floor"),
        ("gate_near_unit_fraction", "Fraction of parameters near unit gate"),
        ("cap_fraction", "Fraction capped by process-variance limit"),
    ]
    for ri, rate in enumerate(RATES):
        ax = axes[ri]
        for method in METHODS:
            rows = read_jsonl(run_path(rate, method, "prequential.jsonl"))
            x = [r["step"] for r in rows]
            for field, label in fields:
                if method == "none" and field != "gate_at_floor_fraction":
                    continue
                values = [r.get(field) for r in rows]
                if any(v is not None for v in values):
                    ax.plot(x, values, color=COLORS[method], lw=.9,
                            alpha=.75 if field == fields[0][0] else .5,
                            linestyle={fields[0][0]:"-", fields[1][0]:"--", fields[2][0]:":"}[field],
                            label=f"{METHODS[method]}: {label}")
        ax.set_ylabel(f"R={rate}\nFraction")
        ax.set_ylim(-.03, 1.03); ax.grid(alpha=.25)
        if ri == 0: ax.legend(fontsize=6, ncol=3)
    axes[-1].set_xlabel("Training minibatch")
    fig.suptitle("Saved gate-floor, near-unit, and cap fractions\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "gate_saturation_trajectories.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_detector_vs_truth():
    fig, axes = plt.subplots(3, 4, figsize=(17, 11), sharex=True)
    for ri, rate in enumerate(RATES):
        for ci, method in enumerate(METHODS):
            ax = axes[ri, ci]
            pre = read_jsonl(run_path(rate, method, "prequential.jsonl"))
            truth = read_jsonl(run_path(rate, method, "environment_truth.jsonl"))
            x = np.asarray([r["step"] for r in pre])
            true = np.asarray([r.get("true_drift_rate_proxy", 0.0) or 0.0 for r in truth])
            persistent = np.asarray([r.get("persistent", 0.0) or 0.0 for r in pre])
            alarms = np.asarray([bool(r.get("alarm")) for r in pre])
            ax.plot(x, true, color="#777777", lw=.8, label="True drift-rate proxy")
            ax2 = ax.twinx()
            ax2.plot(x, persistent, color=COLORS[method], lw=.8, alpha=.8, label="CUSUM persistence")
            if alarms.any(): ax2.scatter(x[alarms], persistent[alarms], s=8, color="#d62728", label="Alarm")
            ax.set_title(f"R={rate} | {METHODS[method]}", fontsize=9)
            ax.grid(alpha=.2)
            if ci == 0: ax.set_ylabel("True drift proxy")
            if ci == 3: ax2.set_ylabel("Detector persistence")
            if ri == 2: ax.set_xlabel("Training minibatch")
    fig.suptitle("Detector persistence and alarms aligned with observed environment drift proxy\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "detector_vs_true_drift.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_surprise_trajectories():
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ri, rate in enumerate(RATES):
        ax = axes[ri]
        for method in METHODS:
            rows = read_jsonl(run_path(rate, method, "prequential.jsonl"))
            x = [r["step"] for r in rows]
            y = [r.get("surprise_z") for r in rows]
            ax.plot(x, y, color=COLORS[method], lw=.8, label=METHODS[method])
        ax.set_ylabel(f"R={rate}\nSurprise z")
        ax.grid(alpha=.25)
        if ri == 0: ax.legend(fontsize=8, ncol=4)
    axes[-1].set_xlabel("Training minibatch")
    fig.suptitle("Prequential surprise trajectories from frozen v5 traces\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "surprise_trajectories.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def make_retention_q_alignment():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, rate in zip(axes, RATES):
        for method in METHODS:
            summary = json.loads(run_path(rate, method, "summary.json").read_text())
            eval_rows = read_jsonl(run_path(rate, method, "evaluations.jsonl"))
            pre_rows = read_jsonl(run_path(rate, method, "prequential.jsonl"))
            historical = summary["retention"]["historical_domain_ids"]
            cum_q = np.cumsum([float(r.get("added_variance_mean") or 0.0) for r in pre_rows])
            steps = np.asarray([r["step"] for r in pre_rows])
            q_at_eval, ret = [], []
            for er in eval_rows:
                t = er["step"]
                active = [d for d in historical
                          if t >= next((r["reference_step"] for r in summary["retention"]["per_domain"] if r["domain"] == d), 10**12)]
                if not active: continue
                idx = int(np.searchsorted(steps, t, side="right") - 1)
                if idx < 0: continue
                q_at_eval.append(float(cum_q[idx]))
                ret.append(float(np.mean([er["accuracies"][d] for d in active])))
            ax.plot(q_at_eval, ret, marker=".", ms=3, lw=.8,
                    color=COLORS[method], label=METHODS[method])
        ax.set_title(f"R={rate}"); ax.set_xlabel("Cumulative mean injected Q")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean accuracy on acquired historical domains")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Descriptive alignment of historical retention with cumulative Q (not causal attribution)\n" + REV, fontsize=10)
    fig.tight_layout()
    p = OUT / "retention_vs_cumulative_q.png"
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def main():
    paths = [run_path(r, m, f) for r in RATES for m in METHODS
             for f in ("summary.json", "manifest.json", "prequential.jsonl",
                       "evaluations.jsonl", "environment_truth.jsonl")]
    missing = [p for p in paths if not p.is_file()]
    if missing: raise SystemExit("missing frozen inputs: " + ", ".join(map(str, missing)))
    if OUT.exists(): raise SystemExit(f"refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True)
    figures = [make_retention_auc(), make_final_forgetting(),
               make_posterior_quantiles(), make_gate_saturation(),
               make_detector_vs_truth(), make_surprise_trajectories(),
               make_retention_q_alignment()]
    manifest = {
        "schema": "drift-aware-bgd-additional-v5-figures-v1",
        "classification": "descriptive one-seed-per-cell figures from frozen B512 v5 traces; no replay or causal claim",
        "repository_revision": REV,
        "source_runs": [str(run_path(r, m, "summary.json").parent.relative_to(ROOT))
                        for r in RATES for m in METHODS],
        "input_hashes": [digest(p) for p in paths],
        "figure_files": [str(p.relative_to(ROOT)) for p in figures],
        "figure_hashes": [digest(p) for p in figures],
        "coverage": {
            "supports": ["retention AUC trajectories reconstructed from evaluator snapshots and registered reference steps",
                         "per-domain final forgetting from saved summary",
                         "final posterior variance-ratio quantiles",
                         "time-varying gate floor/near-unit and cap fractions",
                         "detector persistence/alarms aligned with true drift-rate proxy",
                         "historical accuracy aligned descriptively with cumulative mean Q"],
            "still_unavailable": ["layer-wise Q trajectories",
                                 "parameter-wise cumulative Q",
                                 "per-step gradient and update norm trajectories"],
            "limits": ["B512 v5 is not the proposal B128 protocol",
                       "single seed per method/rate cell",
                       "instrumented historical checkpoints are absent",
                       "retention-Q alignment is descriptive and not causal"]
        }
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)),
                      "figures": manifest["figure_files"],
                      "inputs": len(paths),
                      "still_unavailable": manifest["coverage"]["still_unavailable"]}, indent=2))


if __name__ == "__main__":
    main()
