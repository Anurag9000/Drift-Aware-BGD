"""Derive exact sign-flip feasibility from the frozen experiment PLAN.

No evaluator outcomes, data loading, model weights, or GPUs are accessed.
This is a plan STRUCTURE preflight: without independently declared expected
job/condition counts, it cannot discover an entire omitted condition.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .comparison_protocol import comparison_protocol_sha256
from .analysis import METRICS
from .signflip_resolution import signflip_resolution
from .suite_audit import _method


def inspect_signflip_plan(
    jobs: list, *,
    control: str,
    treatments: tuple[str, ...],
    metrics: tuple[str, ...],
    expected_jobs: int | None = None,
    expected_conditions: int | None = None,
    expected_hypotheses: int | None = None,
    same_seeds_across_conditions: bool = True,
    alpha: float = .05,
    mc_iterations: int = 50000,
    exact_max_n: int = 18,
) -> dict:
    """Calculate actual treatment x metric x condition family and paired n.

    A condition is the full normalized non-treatment experimental protocol
    plus R (the deliberately excluded drift-duration factor). Thus different
    severity, scenario, dataset, model or detector hyperparameters cannot
    silently share a hypothesis. Replicate seeds are NOT hypotheses.
    """
    if not isinstance(jobs,list) or not jobs:
        raise ValueError("Plan must contain at least one job")
    if (not isinstance(control,str) or not control or
            not isinstance(treatments,(tuple,list)) or
            not treatments or any(not isinstance(v,str) or not v or v==control
                                  for v in treatments) or
            len(treatments)!=len(set(treatments))):
        raise ValueError("Control and treatments must be distinct named methods")
    if (not isinstance(metrics,(tuple,list)) or not metrics or
            any(not isinstance(v,str) or not v for v in metrics) or
            len(metrics)!=len(set(metrics))):
        raise ValueError("Metric names must be distinct and predeclared")
    if any(metric not in METRICS for metric in metrics):
        raise ValueError("Unregistered outcome metric in planned hypothesis family")
    if not isinstance(same_seeds_across_conditions,bool):
        raise ValueError("Seed balance policy must be boolean")
    for name,value in (("expected_jobs",expected_jobs),
                       ("expected_conditions",expected_conditions),
                       ("expected_hypotheses",expected_hypotheses)):
        if value is not None and (
            isinstance(value,bool) or not isinstance(value,int) or value<1):
            raise ValueError(f"{name} must be a positive integer")
    expected_methods={control,*treatments}
    grouped=defaultdict(lambda:defaultdict(dict))
    seen_job_ids=set()
    seen_paths=set()
    descriptors={}
    for cfg in jobs:
        digest=cfg.digest()
        if digest in seen_job_ids:
            raise ValueError("Duplicate job configuration digest in plan")
        seen_job_ids.add(digest)
        if cfg.output_dir in seen_paths:
            raise ValueError("Duplicate output directory in plan")
        seen_paths.add(cfg.output_dir)
        method=_method(cfg)
        if method not in expected_methods:
            raise ValueError(f"Unexpected planned method {method!r}")
        protocol=comparison_protocol_sha256(cfg)
        key=(protocol,int(cfg.stream.transition_steps))
        seed=int(cfg.seed)
        # Seed must represent the same RNG streams across all methods in a
        # pair. Do not presume model seed = data seed.
        source=(int(cfg.seed),int(cfg.stream.training_seed),
                int(cfg.stream.transformation_seed))
        if method in grouped[key][seed]:
            raise ValueError("Duplicate method in one condition/seed cell")
        grouped[key][seed][method]=source
        descriptors[key]={
            "protocol_sha256":protocol,"R":int(cfg.stream.transition_steps),
            "scenario":cfg.stream.scenario,"severity":cfg.stream.severity,
            "dataset":cfg.stream.name,
        }
    if expected_jobs is not None and expected_jobs!=len(jobs):
        raise ValueError("Plan job count differs from predeclared expected_jobs")
    if expected_conditions is not None and expected_conditions!=len(grouped):
        raise ValueError("Plan condition count differs from predeclared design")
    seed_sets=[]
    rows=[]
    for key in sorted(grouped):
        by_seed=grouped[key]
        for seed,by_method in sorted(by_seed.items()):
            if set(by_method)!=expected_methods:
                raise ValueError(
                    f"Missing required methods in condition {key} seed {seed}")
            if len(set(by_method.values()))!=1:
                raise ValueError(
                    f"Matched methods use different RNG streams in seed {seed}")
        seeds=set(by_seed)
        seed_sets.append(seeds)
        rows.append({**descriptors[key],
                     "paired_seed_count":len(seeds),
                     "paired_seeds":sorted(seeds)})
    if same_seeds_across_conditions and any(
            seeds!=seed_sets[0] for seeds in seed_sets[1:]):
        raise ValueError(
            "Scientific conditions use different seed sets; declare an "
            "unbalanced study explicitly before inference")
    m=len(grouped)*len(treatments)*len(metrics)
    if expected_hypotheses is not None and expected_hypotheses!=m:
        raise ValueError(
            f"Plan generates {m} statistical hypotheses, not the "
            f"predeclared {expected_hypotheses}")
    for row in rows:
        row["signflip_resolution"]=signflip_resolution(
            row["paired_seed_count"],m,alpha=alpha,
            mc_iterations=mc_iterations,exact_max_n=exact_max_n)
    return {
        "schema":"drift-bgd-plan-derived-signflip-resolution-v1",
        "status":("all_conditions_holm_reachable_on_resolution_only" if all(
            row["signflip_resolution"]["holm_any_rejection_possible"]
            for row in rows)
            else "some_conditions_cannot_reject_under_holm"),
        "planned_jobs":len(jobs),
        "conditions":len(grouped),
        "control":control,"treatments":list(treatments),
        "metrics":list(metrics),
        "hypothesis_family_size":m,
        "paired_seed_count_min":min(len(x) for x in seed_sets),
        "paired_seed_count_max":max(len(x) for x in seed_sets),
        "all_conditions_same_seed_set":all(
            x==seed_sets[0] for x in seed_sets),
        "minimum_paired_seeds_first_holm":rows[0][
            "signflip_resolution"]["minimum_pairs_first_holm"],
        "all_conditions_holm_reachable":all(
            row["signflip_resolution"]["holm_any_rejection_possible"]
            for row in rows),
        "all_conditions_estimator_holm_reachable":all(
            row["signflip_resolution"]["estimator_holm_any_rejection_possible"]
            for row in rows),
        "conditions_detail":rows,
        "warning":(
            "No GPU or data is read. Resolution is NOT power or publication "
            "evidence; an omitted complete experimental condition requires "
            "a separate predeclared expected_conditions/expected_jobs audit."),
    }


def preflight_signflip_plan(path: str | Path, **kwargs) -> dict:
    from .experiments import read_plan
    return inspect_signflip_plan(read_plan(path),**kwargs)
