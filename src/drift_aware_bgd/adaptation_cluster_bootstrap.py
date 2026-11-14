"""Seed-clustered paired uncertainty for censored adaptation recovery.

Each bootstrap draw resamples COMPLETE training seeds together across both
methods. All recurrent transitions in a seed move as one block, preserving
within-learner dependence and treatment/control pairing.

This procedure is descriptive percentile-bootstrap uncertainty. It does not
justify iid-transition inference, informative-censoring assumptions or
unadjusted multiple-hypothesis publication claims.
"""
from __future__ import annotations

import math
import random

from .adaptation_survival import adaptation_survival


def _percentile(values: list[float], probability: float) -> float:
    ordered=sorted(values)
    x=(len(ordered)-1)*probability
    low=int(x)
    high=min(low+1,len(ordered)-1)
    weight=x-low
    return ordered[low]*(1-weight)+ordered[high]*weight


def _metric_summary(seed_map: dict[str,list[dict]], sampled: list[str],
                    tau: float) -> dict[str,float]:
    events=[]
    for seed in sampled:
        events.extend(seed_map[seed])
    if not events:
        raise ValueError("No adaptation events in seed-cluster resample")
    report=adaptation_survival({"status":"ok","events":events},tau=tau)
    if report["status"]!="ok" or report["restricted_mean_delay"] is None:
        raise ValueError("No censoring-eligible recovery events for this cluster sample")
    n=len(events)
    return {
        "restricted_mean_unconfirmed_updates":float(report["restricted_mean_delay"]),
        "already_at_target_fraction":sum(
            x["status"]=="already_at_target" for x in events)/n,
        "not_observed_fraction":sum(x["status"]=="not_observed" for x in events)/n,
        "confirmed_fraction_of_all_shifts":sum(x["status"]=="attained" for x in events)/n,
        "eligible_event_fraction":sum(x["status"] in ("attained","right_censored")
                                      for x in events)/n,
    }


def seed_clustered_adaptation_contrast(
    by_method: dict[str,dict[str,list[dict]]], *,
    control: str,
    treatment: str,
    tau: float,
    bootstrap_samples: int=2000,
    bootstrap_seed: int=17,
) -> dict:
    """Seed-paired cluster bootstrap of a prespecified recovery-time endpoint.

    Each matched seed must identify recovery through tau: either provide
    sufficient follow-up of unrecovered episodes or have fully resolved its
    at-risk population. Every seed needs an observed recovery-eligible event
    in both arms. No bootstrap replicate extrapolates censored survival.
    """
    if not control or not treatment or control==treatment:
        raise ValueError("Control and treatment must identify different methods")
    if (isinstance(tau,bool) or not isinstance(tau,(int,float)) or
            not math.isfinite(tau) or tau<=0):
        raise ValueError("tau must be a positive finite prespecified horizon")
    if (isinstance(bootstrap_samples,bool) or
            not isinstance(bootstrap_samples,int) or
            not 200<=bootstrap_samples<=100000):
        raise ValueError("Bootstrap requires 200..100000 seeded replicates")
    if isinstance(bootstrap_seed,bool) or not isinstance(bootstrap_seed,int):
        raise ValueError("Bootstrap seed must be an integer")
    if control not in by_method or treatment not in by_method:
        raise ValueError("Missing named control/treatment in adaptation study")
    seeds=sorted(by_method[control])
    if len(seeds)<2 or set(seeds)!=set(by_method[treatment]):
        raise ValueError("Paired cluster inference needs >=2 identical completed seeds")
    translated={}
    for method in (control,treatment):
        per_seed={}
        for seed in seeds:
            original=by_method[method][seed]
            parsed=[]
            for row in original:
                status=row.get("status")
                event={"status":status}
                for key in ("confirmation_delay","measured_followup_updates"):
                    raw=row.get(key)
                    if raw not in ("",None,"None"):
                        value=float(raw)
                        if not math.isfinite(value) or value<0:
                            raise ValueError("Invalid censoring or recovery time")
                        event[key]=value
                parsed.append(event)
            observed=[
                event["confirmation_delay"] if event["status"]=="attained"
                else event["measured_followup_updates"]
                for event in parsed
                if event["status"] in ("attained","right_censored")
            ]
            if not observed:
                raise ValueError(
                    f"No measured recovery event for {method} on seed {seed}")
            try:
                adaptation_survival({"status":"ok","events":parsed},tau=tau)
            except ValueError as exc:
                raise ValueError(
                    f"Prespecified tau exceeds identifiable recovery followup "
                    f"for {method} on seed {seed}") from exc
            per_seed[seed]=parsed
        translated[method]=per_seed

    rng=random.Random(bootstrap_seed)
    estimated={
        method:_metric_summary(translated[method],seeds,tau)
        for method in (control,treatment)
    }
    keys=tuple(estimated[control])
    replicates={key:[] for key in keys}
    for _ in range(bootstrap_samples):
        sampled=rng.choices(seeds,k=len(seeds))
        a=_metric_summary(translated[control],sampled,tau)
        b=_metric_summary(translated[treatment],sampled,tau)
        for key in keys:
            replicates[key].append(b[key]-a[key])
    contrasts={}
    for key in keys:
        values=replicates[key]
        contrasts[key]={
            "control":estimated[control][key],
            "treatment":estimated[treatment][key],
            "treatment_minus_control":estimated[treatment][key]-
                                      estimated[control][key],
            "cluster_percentile_95_low":_percentile(values,.025),
            "cluster_percentile_95_high":_percentile(values,.975),
        }
    return {
        "status":"exploratory_seed_clustered_bootstrap",
        "control":control,"treatment":treatment,
        "matched_seeds":seeds,"matched_seed_count":len(seeds),
        "resampling_unit":"whole_seed_trajectory_with_paired_methods",
        "bootstrap_samples":bootstrap_samples,
        "bootstrap_seed":bootstrap_seed,
        "restricted_horizon_updates":float(tau),
        "contrasts":contrasts,
        "limitations":(
            "Small seed counts give unstable percentile intervals; informative "
            "censoring is possible. Recurrent events are dependent; seeds are "
            "the independent clusters. Intervals are not multiplicity-adjusted "
            "or sufficient for confirmatory significance claims."),
    }
