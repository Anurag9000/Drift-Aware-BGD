"""Design-stratified paired inference: never mix incomparable drift experiments."""
from __future__ import annotations

from pathlib import Path
import csv
import json
import numpy as np

# Physical and statistical conditions which must stay fixed in a paired
# comparison. Distinct modes/MC budgets are never silently pooled together.
DESIGN_KEYS = (
    "evaluation_split",
    "comparison_protocol_sha256", "code_fingerprint",
    "dataset", "scenario", "ramp",
    "severity", "batch_size", "total_steps", "validation_size",
    "max_eval_examples", "mc_samples", "prediction_samples",
    "model_hidden", "num_domains", "bgd_backend", "model_source",
    "model_initialization", "detector_mode", "constant_budget_sha256",
    "matched_q_calibration_sha256","matched_q_audit_sha256",
    "detector_calibration_sha256", "detector_audit_sha256",
    "closed_loop_audit_sha256",
)
DEFAULTS = {
    "evaluation_split":"test",
    "comparison_protocol_sha256":"unspecified",
    "code_fingerprint":"unspecified",
    "dataset":"unspecified", "scenario":"balanced", "ramp":"linear",
    "severity":"strong", "batch_size":"128", "total_steps":"20000",
    "validation_size":"5000", "max_eval_examples":"1000", "mc_samples":"10",
    "prediction_samples":"10", "model_hidden":"200", "num_domains":"5",
    "bgd_backend":"independent", "model_source":"modern",
    "model_initialization":"pytorch_default", "detector_mode":"ema",
    "constant_budget_sha256":"",
    "matched_q_calibration_sha256":"",
    "matched_q_audit_sha256":"",
    "detector_calibration_sha256":"",
    "detector_audit_sha256":"", "closed_loop_audit_sha256":"",
}
METRICS = {
    "prequential_nll", "prequential_accuracy", "prequential_brier",
    "latent_rate_correlation", "latent_rate_spearman",
    "latent_rate_average_precision", "latent_rate_positive_only_correlation",
    "gaussian_population_rate_average_precision",
    "gaussian_population_rate_correlation",
    "gaussian_population_rate_spearman",
    "final_mean_brier", "final_mean_ece", "final_mean_accuracy",
    "final_forgetting", "retention_auc", "wall_seconds",
    "detection_recall", "detection_f1", "detection_delay", "false_alarms_per_1000",
    "final_posterior_variance_mean","final_plasticity_ratio_mean",
    "final_plasticity_fraction_below_10pct",
    "final_effective_mean_update_coeff",
    "final_posterior_entropy_nats","final_gradient_rms",
}


def _design(row: dict) -> tuple:
    return tuple(str(row.get(key, DEFAULTS[key])) for key in DESIGN_KEYS)


def _descriptor(design: tuple) -> dict:
    return dict(zip(DESIGN_KEYS, design))


def read_aggregates(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def _target_label(targets: list[str]) -> str:
    return targets[0] if len(set(targets)) == 1 else "per_seed"


def _require_one_target_revision(seeds: list[int]) -> None:
    if len(set(seeds)) != len(seeds):
        raise ValueError("One seed was scored against two adaptation target revisions")


def _build_observations(rows: list[dict], metric: str) -> dict:
    if metric not in METRICS:
        raise ValueError(f"Unregistered metric: {metric}")
    observed = {}
    source_seeds = {}
    for row in rows:
        value = row.get(metric)
        if value is None or value in ("", "None"):
            continue
        scalar = float(value)
        if not np.isfinite(scalar):
            raise ValueError("Nonfinite data in scientific aggregates")
        # Stationary targets are trained per seed, so their hash identifies a
        # matched cell (all methods of one seed), never a cross-seed stratum.
        condition = (_design(row), int(row["R"]), int(row["seed"]),
                     row.get("adaptation_targets_sha256") or "")
        source_identity = (row.get("training_seed"),
                           row.get("transformation_seed"),
                           row.get("dataset_fingerprint_sha256"))
        if condition in source_seeds and source_seeds[condition] != source_identity:
            raise ValueError(
                "Inconsistent source stream seeds or dataset content within a paired experiment")
        source_seeds[condition] = source_identity
        slot = observed.setdefault(condition, {})
        method = row["method"]
        if method in slot:
            raise ValueError(f"Duplicate method within experiment condition: {method}")
        slot[method] = scalar
    return observed


def paired_effects(rows: list[dict], *, treatment: str = "selective",
                   control: str = "none", metric: str = "prequential_nll",
                   bootstrap_samples: int = 5000, bootstrap_seed: int = 17) -> list[dict]:
    """Bootstrapped seed-paired difference within the same scientific protocol.

    The underlying observations must have identical data/schedule shape,
    architecture, MC budget and evaluation split. Never impute missing pairs.
    """
    if bootstrap_samples < 100:
        raise ValueError("Bootstrap sample count too small")
    observed = _build_observations(rows, metric)
    effects = {}
    targets = {}
    for (design, rate, seed, target), methods in observed.items():
        if treatment in methods and control in methods:
            effects.setdefault((design, rate), []).append((
                seed, methods[treatment]-methods[control]))
            targets.setdefault((design, rate), []).append(target)
    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for (design, rate), pairs in sorted(effects.items()):
        ordered = sorted(pairs)
        _require_one_target_revision([seed for seed, _ in ordered])
        arr = np.asarray([value for _,value in ordered], dtype=float)
        if len(arr) < 2:
            lo,hi = None,None
        else:
            samples = rng.choice(arr,size=(bootstrap_samples,len(arr)),replace=True)
            lo,hi = (float(x) for x in np.quantile(samples.mean(axis=1),[.025,.975]))
        output.append({
            **_descriptor(design), "R":rate,
            "adaptation_targets_sha256":_target_label(targets[(design, rate)]),
            "control":control, "treatment":treatment, "metric":metric,
            "n_pairs":len(arr), "seeds":[s for s,_ in ordered],
            "paired_mean_difference":float(arr.mean()),
            "paired_std_difference":float(arr.std(ddof=1)) if len(arr)>1 else None,
            "bootstrap_95_low":lo, "bootstrap_95_high":hi,
        })
    return output


def rate_interactions(rows: list[dict], *,
                      metric: str = "prequential_nll",
                      treatment: str = "selective", control: str = "none",
                      anchor_R: int = 0,
                      bootstrap_samples: int = 5000,
                      bootstrap_seed: int = 19) -> list[dict]:
    """Paired rate-by-method difference-in-differences on matched seeds.

    At rate R: (treatment_R - control_R) -
               (treatment_anchor - control_anchor).
    """
    if bootstrap_samples < 100:
        raise ValueError("Bootstrap sample count too small")
    observed = _build_observations(rows, metric)
    designs = sorted({key[0] for key in observed})
    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for design in designs:
        rates = sorted({r for d,r,_,_ in observed if d==design and r!=anchor_R})
        for rate in rates:
            available = sorted({(s,t) for d,r,s,t in observed
                                if d==design and r in (rate,anchor_R)})
            deltas, matched, used = [], [], []
            for seed, target in available:
                current = observed.get((design,rate,seed,target),{})
                baseline = observed.get((design,anchor_R,seed,target),{})
                if all(m in current and m in baseline for m in (treatment,control)):
                    deltas.append((current[treatment]-current[control]) -
                                  (baseline[treatment]-baseline[control]))
                    matched.append(seed)
                    used.append(target)
            if not deltas:
                continue
            _require_one_target_revision(matched)
            arr = np.asarray(deltas,dtype=float)
            if len(arr)<2:
                lo,hi=None,None
            else:
                samples=rng.choice(arr,size=(bootstrap_samples,len(arr)),replace=True)
                lo,hi=(float(x) for x in np.quantile(samples.mean(axis=1),[.025,.975]))
            output.append({
                **_descriptor(design), "R":rate, "anchor_R":anchor_R,
                "adaptation_targets_sha256":_target_label(used),
                "treatment":treatment, "control":control, "metric":metric,
                "n_matched_seeds":len(matched), "seeds":matched,
                "mean_interaction":float(arr.mean()),
                "bootstrap_95_low":lo, "bootstrap_95_high":hi,
                "meaning":"Change in method advantage relative to anchor duration",
            })
    return output


def pareto_front(rows: list[dict], *,
                 group_keys: tuple | None = None) -> list[dict]:
    """Seed-matched non-dominated NLL/forgetting/retention frontiers.

    Every compared method in a design stratum uses EXACTLY the same set
    of completed seeds. Otherwise a single poor/failed seed can distort a
    mean and appear as a false scientific advantage. If zero seeds overlap,
    do not construct a comparable frontier.
    """
    if group_keys is None:
        group_keys=(*DESIGN_KEYS,"R")
    grouped={}
    data_by_group_and_seed={}
    for row in rows:
        try:
            objective=(float(row["prequential_nll"]),
                       float(row["final_forgetting"]),
                       -float(row["retention_auc"]))
        except (TypeError,ValueError,KeyError):
            continue
        if any(not np.isfinite(x) for x in objective):
            continue
        if "seed" not in row:
            raise ValueError("Pareto comparison requires original per-run seed identity")
        group=tuple(str(row.get(k,DEFAULTS.get(k,"unknown"))) for k in group_keys)
        method=str(row["method"])
        seed=str(row["seed"])
        fingerprint=row.get("dataset_fingerprint_sha256")
        source_key=(group,seed)
        if (source_key in data_by_group_and_seed and
                data_by_group_and_seed[source_key]!=fingerprint):
            raise ValueError(
                "Different dataset contents detected for same-seed Pareto comparison")
        data_by_group_and_seed[source_key]=fingerprint
        collection=grouped.setdefault(group,{}).setdefault(method,{})
        if seed in collection:
            raise ValueError("Duplicate method/seed within a Pareto design stratum")
        collection[seed]=objective
    front=[]
    for group,methods in sorted(grouped.items()):
        common=set.intersection(*(set(per_seed) for per_seed in methods.values()))
        if not common:
            continue
        matched=sorted(common)
        means={
            method:np.array([per_seed[seed] for seed in matched]).mean(axis=0)
            for method,per_seed in methods.items()
        }
        for method,obj in means.items():
            if not any(
                    competitor!=method and np.all(other<=obj) and np.any(other<obj)
                    for competitor,other in means.items()):
                front.append({
                    **dict(zip(group_keys,group)),"method":method,
                    "n_matched_seeds":len(matched),"matched_seeds":matched,
                    "methods_compared":len(methods),
                    "mean_nll":float(obj[0]),
                    "mean_final_forgetting":float(obj[1]),
                    "mean_retention_auc":float(-obj[2]),
                })
    return front



def export_analysis(aggregated_csv: str | Path, output: str | Path) -> dict:
    rows=read_aggregates(aggregated_csv)
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    effects = {}
    for field in ("prequential_nll", "prequential_accuracy",
                  "prequential_brier", "final_mean_brier", "final_mean_ece",
                  "latent_rate_correlation", "latent_rate_spearman",
                  "latent_rate_average_precision",
                  "latent_rate_positive_only_correlation",
                  "gaussian_population_rate_average_precision",
                  "gaussian_population_rate_correlation",
                  "gaussian_population_rate_spearman",
                  "final_forgetting", "retention_auc", "wall_seconds",
                  "detection_recall", "detection_f1", "detection_delay",
                  "false_alarms_per_1000"):
        effects[field] = paired_effects(rows, metric=field)
    interactions = {}
    for field in ("prequential_nll", "prequential_accuracy",
                  "final_forgetting", "retention_auc"):
        interactions[field] = {
            method:rate_interactions(rows,metric=field,treatment=method)
            for method in ("constant","uniform","selective","rate_selective")
        }
    frontier=pareto_front(rows)
    # Original-source proposal contrasts remain distinct from old exploratory
    # selective/constant methods and from other optimizer backends.
    proposal_controls = ("none", "proposal_constant", "proposal_global")
    proposal_pairs = {
        key: {control: paired_effects(
            rows, treatment="proposal_selective", control=control, metric=key)
            for control in proposal_controls}
        for key in ("prequential_nll", "prequential_accuracy",
                    "final_forgetting", "retention_auc", "wall_seconds")
    }
    proposal_interactions = {
        key: {control: rate_interactions(
            rows, treatment="proposal_selective", control=control, metric=key)
            for control in proposal_controls}
        for key in ("prequential_nll", "prequential_accuracy",
                    "final_forgetting", "retention_auc")
    }
    (out/"proposal_paired_effects.json").write_text(
        json.dumps(proposal_pairs,indent=2)+"\n")
    (out/"proposal_rate_interactions.json").write_text(
        json.dumps(proposal_interactions,indent=2)+"\n")
    (out/"paired_effects.json").write_text(json.dumps(effects,indent=2)+"\n")
    (out/"rate_interactions.json").write_text(json.dumps(interactions,indent=2)+"\n")
    (out/"pareto_front.json").write_text(json.dumps(frontier,indent=2)+"\n")
    return {"rows":len(rows), "paired_tables":len(effects),
            "rate_interaction_metrics":len(interactions),
            "pareto_entries":len(frontier), "output":str(out)}
