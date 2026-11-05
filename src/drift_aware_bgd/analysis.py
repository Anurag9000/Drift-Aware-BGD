"""Paired, auditable descriptive statistics and Pareto analysis over validated runs."""
from __future__ import annotations
from pathlib import Path
import csv
import json
import numpy as np


def read_aggregates(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def paired_effects(rows: list[dict], *, treatment: str = "selective",
                   control: str = "none", metric: str = "prequential_nll",
                   bootstrap_samples: int = 5000, bootstrap_seed: int = 17) -> list[dict]:
    """Use exact common severity/R/seed pairs. Never compare unpaired means."""
    if metric not in {"prequential_nll", "prequential_accuracy", "final_mean_accuracy",
                      "final_forgetting", "retention_auc", "wall_seconds"}:
        raise ValueError("Metric has no registered paired-analysis semantics")
    if bootstrap_samples < 100:
        raise ValueError("Bootstrap sample count too small")
    grouped = {}
    for row in rows:
        val = row.get(metric)
        if val in (None, "", "None"):
            continue
        key = (row["severity"], int(row["R"]), int(row["seed"]))
        grouped.setdefault(key, {})[row["method"]] = float(val)
    effects = {}
    for (severity, R, seed), values in grouped.items():
        if treatment in values and control in values:
            delta = values[treatment]-values[control]
            effects.setdefault((severity,R), []).append((seed, delta))
    rng = np.random.default_rng(bootstrap_seed)
    result = []
    for (severity, rate), pairs in sorted(effects.items()):
        arr = np.array([val for _, val in sorted(pairs)], dtype=float)
        if len(arr) < 2:
            lo, hi = None, None
        else:
            samples = rng.choice(arr, size=(bootstrap_samples, len(arr)), replace=True)
            lo, hi = (float(x) for x in np.quantile(samples.mean(axis=1), [.025,.975]))
        result.append({"severity": severity, "R": rate, "control": control,
                       "treatment": treatment, "metric": metric, "n_pairs": len(arr),
                       "seeds": sorted(seed for seed,_ in pairs),
                       "paired_mean_difference": float(arr.mean()),
                       "paired_std_difference": float(arr.std(ddof=1)) if len(arr)>1 else None,
                       "bootstrap_95_low": lo, "bootstrap_95_high": hi})
    return result


def pareto_front(rows: list[dict], *, group_keys=("severity","R")) -> list[dict]:
    """Non-dominated models: minimize NLL and forgetting, maximize retention AUC."""
    groups = {}
    for row in rows:
        try:
            objective = (float(row["prequential_nll"]),
                         float(row["final_forgetting"]),
                         -float(row["retention_auc"]))
        except (TypeError, ValueError):
            continue
        if any(not np.isfinite(x) for x in objective):
            continue
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append((row,objective))
    front = []
    for key, candidates in groups.items():
        means = {}
        for row,obj in candidates:
            means.setdefault(row["method"], []).append(obj)
        mean_obj = {m: np.array(xs).mean(axis=0) for m,xs in means.items()}
        for method, obj in mean_obj.items():
            if not any(other != method and
                       np.all(other_obj <= obj) and np.any(other_obj < obj)
                       for other,other_obj in mean_obj.items()):
                front.append({**dict(zip(group_keys,key)), "method": method,
                              "mean_nll": float(obj[0]),
                              "mean_final_forgetting": float(obj[1]),
                              "mean_retention_auc": float(-obj[2])})
    return front


def export_analysis(aggregated_csv: str | Path, output: str | Path) -> dict:
    rows = read_aggregates(aggregated_csv)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    effects = {}
    for field in ("prequential_nll", "prequential_accuracy", "final_forgetting",
                  "retention_auc", "wall_seconds"):
        effects[field] = paired_effects(rows, metric=field)
    frontier = pareto_front(rows)
    (out/"paired_effects.json").write_text(json.dumps(effects, indent=2)+"\n")
    (out/"pareto_front.json").write_text(json.dumps(frontier, indent=2)+"\n")
    return {"rows": len(rows), "paired_tables": len(effects),
            "pareto_entries": len(frontier), "output": str(out)}
