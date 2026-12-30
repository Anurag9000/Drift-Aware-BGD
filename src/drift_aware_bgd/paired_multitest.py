"""Paired, design-stratified sign-flip inference with multiple testing correction.

This module never tunes model hyperparameters, sees domain IDs as model inputs,
or executes training. Permutation p-values test a sharp paired sign-symmetry
null; they are not sufficient evidence of publication readiness.
"""
from __future__ import annotations

from collections import defaultdict
import itertools
import json
import math
import random
import statistics

from .analysis import DESIGN_KEYS, DEFAULTS, METRICS, read_aggregates
from .signflip_resolution import (
    min_two_sided_signflip_p, signflip_resolution,
)


def exact_or_mc_signflip(differences: list[float], *,
                         iterations: int = 50000,
                         seed: int = 19,
                         exact_max_n: int = 18) -> dict:
    if not differences or any(
            isinstance(v,bool) or not isinstance(v,(int,float)) or
            not math.isfinite(v) for v in differences):
        raise ValueError("Paired differences must be nonempty and finite")
    if (isinstance(iterations,bool) or not isinstance(iterations,int) or
            iterations<100 or isinstance(seed,bool) or not isinstance(seed,int) or
            isinstance(exact_max_n,bool) or not isinstance(exact_max_n,int) or
            not 1<=exact_max_n<=18):
        raise ValueError("Invalid sign-flip inference controls")
    vals=tuple(float(x) for x in differences)
    observed=abs(sum(vals))
    tolerance=1e-12*max(1.0,observed)
    n=len(vals)
    if n<=exact_max_n:
        extreme=0
        total=1<<n
        for signs in itertools.product((-1.,1.),repeat=n):
            stat=abs(sum(x*s for x,s in zip(vals,signs)))
            if stat>=observed-tolerance:
                extreme+=1
        return {"p_value":extreme/total,
                "exact":True,"permutations":total,
                "statistic_abs_sum":observed}
    rng=random.Random(seed)
    extreme=0
    for _ in range(iterations):
        stat=abs(sum(x if rng.getrandbits(1) else -x for x in vals))
        if stat>=observed-tolerance:
            extreme+=1
    # Conservative add-one correction prevents a zero finite-MC p value.
    return {"p_value":max(
                (extreme+1)/(iterations+1),
                min_two_sided_signflip_p(n)),
            "exact":False,"permutations":iterations,
            "statistic_abs_sum":observed}


def adjusted_pvalues(pvalues: list[float], *, method: str) -> list[float]:
    """BH controls FDR under appropriate dependency assumptions; Holm FWER."""
    if method not in {"bh","holm"}:
        raise ValueError("Unknown multiple-testing correction")
    if any(isinstance(p,bool) or not isinstance(p,(int,float)) or
           not math.isfinite(p) or not 0<=p<=1 for p in pvalues):
        raise ValueError("P-values must be finite probabilities")
    n=len(pvalues)
    if not n:
        return []
    order=sorted(range(n),key=lambda i:(pvalues[i],i))
    result=[1.0]*n
    if method=="bh":
        current=1.
        for rank in range(n,0,-1):
            index=order[rank-1]
            current=min(current,n*float(pvalues[index])/rank)
            result[index]=min(1.,current)
    else:
        current=0.
        for rank,index in enumerate(order):
            current=max(current,(n-rank)*float(pvalues[index]))
            result[index]=min(1.,current)
    return result


def _bootstrap_ci(differences: list[float], *,
                  samples: int, seed: int) -> tuple[float | None,float | None]:
    if len(differences)<2:
        return None,None
    if samples<100:
        raise ValueError("At least 100 bootstrap replicates required")
    rng=random.Random(seed)
    n=len(differences)
    estimates=sorted(sum(rng.choice(differences) for _ in range(n))/n
                     for _ in range(samples))
    def quantile(p):
        index=p*(len(estimates)-1)
        lo=int(math.floor(index))
        hi=min(len(estimates)-1,lo+1)
        weight=index-lo
        return estimates[lo]*(1-weight)+estimates[hi]*weight
    return quantile(.025),quantile(.975)


def paired_multitest_inference(
    rows: list[dict], *,
    treatment: str = "proposal_selective",
    control: str = "none",
    metrics: tuple[str,...] = ("prequential_nll","final_mean_accuracy"),
    exact_max_n: int = 18,
    iterations: int = 50000,
    bootstrap_samples: int = 5000,
    seed: int = 17,
    allow_incomplete_pairs: bool = False,
) -> dict:
    """Stratify by full scientific protocol, rate and random seed.

    All hypotheses in the returned family are adjusted together across
    metrics AND condition strata. Do not silently discard a missing paired
    method or mix validation and test results.
    """
    if treatment==control or not treatment or not control:
        raise ValueError("Treatment and control must be distinct nonempty labels")
    if (not metrics or len(set(metrics))!=len(metrics) or
            any(m not in METRICS for m in metrics)):
        raise ValueError("Unknown or repeated registered outcome metric")
    if not isinstance(allow_incomplete_pairs,bool):
        raise ValueError("Pair-missing policy must be boolean")
    if not rows:
        raise ValueError("No aggregate experiments provided")
    by_condition=defaultdict(dict)
    for row in rows:
        method=row.get("method")
        if method not in {treatment,control}:
            continue
        try:
            design=tuple(str(row.get(k,DEFAULTS[k])) for k in DESIGN_KEYS)
            rate=int(row["R"])
            seed_id=int(row["seed"])
            key=(design,rate,seed_id,row.get("adaptation_targets_sha256") or "")
            if method in by_condition[key]:
                raise ValueError("Duplicate paired treatment cell")
            source=(row.get("training_seed"),
                    row.get("transformation_seed"),
                    row.get("dataset_fingerprint_sha256"))
            if any(v is None or str(v).strip() in {"", "None"}
                   for v in source):
                raise ValueError(
                    "Seed-paired scientific inference requires explicit dataset "
                    "fingerprint and model/stream seed provenance")
            if "evaluation_split" not in row or row["evaluation_split"] not in {
                    "validation","test"}:
                raise ValueError("Every paired comparison requires explicit evaluation split")
            vals={}
            for metric in metrics:
                raw=row.get(metric)
                if raw in (None,"","None"):
                    vals[metric]=None
                else:
                    value=float(raw)
                    if not math.isfinite(value):
                        raise ValueError("Nonfinite paired outcome")
                    vals[metric]=value
            by_condition[key][method]=(source,vals)
        except (KeyError,TypeError) as exc:
            raise ValueError("Incomplete paired scientific identity") from exc
    if not by_condition:
        raise ValueError("Neither requested method appears in aggregates")
    groups=defaultdict(lambda:defaultdict(list))
    missing=[]
    targets=defaultdict(set)
    for (design,rate,seed_id,target),cells in sorted(by_condition.items()):
        if treatment not in cells or control not in cells:
            missing.append({"R":rate,"seed":seed_id,
                            "present_methods":sorted(cells)})
            continue
        source_t,vals_t=cells[treatment]
        source_c,vals_c=cells[control]
        if source_t!=source_c:
            raise ValueError("Paired methods used different training/transform/dataset sources")
        for metric in metrics:
            if vals_t[metric] is None or vals_c[metric] is None:
                missing.append({"R":rate,"seed":seed_id,"metric":metric,
                                "reason":"missing outcome"})
                continue
            targets[(design,rate)].add(target)
            groups[(design,rate)][metric].append(
                (seed_id,vals_t[metric]-vals_c[metric]))
    if missing and not allow_incomplete_pairs:
        raise ValueError(f"Refusing incomplete paired dataset: {len(missing)} cells")
    output=[]
    for (design,rate),by_metric in sorted(groups.items()):
        for metric in metrics:
            pairs=sorted(by_metric.get(metric,[]))
            if not pairs:
                continue
            if len(set(seed_id for seed_id,_ in pairs))!=len(pairs):
                raise ValueError("Repeated statistical seed within condition")
            values=[d for _,d in pairs]
            inference=exact_or_mc_signflip(
                values,iterations=iterations,seed=seed,exact_max_n=exact_max_n)
            lo,hi=_bootstrap_ci(values,samples=bootstrap_samples,seed=seed)
            mean=statistics.fmean(values)
            output.append({
                **dict(zip(DESIGN_KEYS,design)),
                "R":rate, "metric":metric,"treatment":treatment,
                "adaptation_targets_sha256":(
                    next(iter(targets[(design,rate)]))
                    if len(targets[(design,rate)])==1 else "per_seed"),
                "control":control,"paired_seed_count":len(values),
                "paired_seed_ids":[p[0] for p in pairs],
                "effect_treatment_minus_control":mean,
                "sample_sd":statistics.stdev(values) if len(values)>1 else None,
                "bootstrap_95_lower":lo,"bootstrap_95_upper":hi,
                "signflip_p_value":inference["p_value"],
                "signflip_exact":inference["exact"],
                "signflip_permutations":inference["permutations"],
                "signflip_statistic":inference["statistic_abs_sum"],
            })
    if not output:
        raise ValueError("No complete paired scientific contrasts")
    pvalues=[r["signflip_p_value"] for r in output]
    for method,key in (("bh","bh_adjusted_q"),("holm","holm_adjusted_p")):
        adjusted=adjusted_pvalues(pvalues,method=method)
        for row,value in zip(output,adjusted):
            row[key]=value
    resolution=[
        signflip_resolution(row["paired_seed_count"],len(output),
                            alpha=.05,mc_iterations=iterations,
                            exact_max_n=exact_max_n)
        for row in output
    ]
    for row,limit in zip(output,resolution):
        row["exact_p_resolution_floor"]=limit["minimal_two_sided_exact_p"]
        row["possible_nominal_p_under_005"]=limit["nominal_significance_possible"]
        row["possible_first_holm_rejection_under_005"]=limit[
            "holm_any_rejection_possible"]
        row["possible_estimator_holm_rejection_under_005"]=limit[
            "estimator_holm_any_rejection_possible"]
    resolution_audit={
        "alpha":0.05,"hypothesis_family_size":len(output),
        "all_contrasts_nominally_testable":all(
            x["nominal_significance_possible"] for x in resolution),
        "estimator_mode_by_contrast":[x["estimator_mode"] for x in resolution],
        "any_contrast_estimator_holm_rejection_feasible":any(
            x["estimator_holm_any_rejection_possible"] for x in resolution),
        "any_contrast_first_holm_rejection_feasible":any(
            x["holm_any_rejection_possible"] for x in resolution),
        "smallest_p_resolution":min(
            x["minimal_two_sided_exact_p"] for x in resolution),
        "smallest_first_holm_adjusted_p":min(
            x["minimal_first_holm_adjusted_p"] for x in resolution),
        "smallest_estimator_first_holm_adjusted_p":min(
            x["minimal_estimator_first_holm_adjusted_p"] for x in resolution),
        "minimum_paired_seeds_for_nominal_005":resolution[0]["minimum_pairs_nominal"],
        "minimum_paired_seeds_for_first_holm_005":resolution[0]["minimum_pairs_first_holm"],
        "warning":(
            "Feasibility is a lower bound on attainable p values, not power. "
            "When no first Holm rejection is feasible, no possible outcomes "
            "can support a Holm-adjusted p<=0.05 under this exact test family."),
    }
    return {"schema":"drift-bgd-paired-multitest-v1",
            "signflip_resolution_audit":resolution_audit,
            "treatment":treatment,"control":control,
            "metrics":list(metrics),"hypothesis_family_size":len(output),
            "comparisons":output,"missing_pairs":missing,
            "allow_incomplete_pairs":allow_incomplete_pairs,
            "statistical_unit":"independent model-and-stream seed",
            "estimand":"paired treatment-minus-control difference",
            "pvalue_null":"sharp paired sign-exchangeability null",
            "warning":("Exploratory statistical comparisons; adjust over all "
                       "predeclared metrics and condition strata, report effect sizes "
                       "and confidence intervals; do not tune on confirmatory test data")}
            

def paired_multitreatment_inference(
    rows: list[dict], *,
    treatments: tuple[str,...],
    control: str = "none",
    metrics: tuple[str,...] = ("prequential_nll","final_mean_accuracy"),
    exact_max_n: int = 18,
    iterations: int = 50000,
    bootstrap_samples: int = 5000,
    seed: int = 17,
    allow_incomplete_pairs: bool = False,
) -> dict:
    """One Holm/BH family for ALL predeclared treatment-vs-control claims.

    Applying corrections separately to each intervention family is not a
    substitute for controlling multiplicity across all planned comparisons.
    Pairs remain matched by original model and stream seed.
    """
    if (not isinstance(treatments,(tuple,list)) or not treatments or
            any(not isinstance(t,str) or not t or t==control for t in treatments) or
            len(treatments)!=len(set(treatments))):
        raise ValueError("Treatments must be distinct, nonempty, and different from control")
    comparisons=[]
    omissions=[]
    for treatment in treatments:
        single=paired_multitest_inference(
            rows,treatment=treatment,control=control,metrics=metrics,
            exact_max_n=exact_max_n,iterations=iterations,
            bootstrap_samples=bootstrap_samples,seed=seed,
            allow_incomplete_pairs=allow_incomplete_pairs)
        comparisons.extend(single["comparisons"])
        omissions.extend({**missing,"treatment":treatment}
                         for missing in single["missing_pairs"])
    if not comparisons:
        raise ValueError("No complete multi-treatment hypotheses")
    m=len(comparisons)
    raw=[row["signflip_p_value"] for row in comparisons]
    for correction,key in (("bh","bh_adjusted_q"),("holm","holm_adjusted_p")):
        adjusted=adjusted_pvalues(raw,method=correction)
        for row,val in zip(comparisons,adjusted):
            row[key]=val
    resolution=[
        signflip_resolution(row["paired_seed_count"],m,alpha=.05,
                            mc_iterations=iterations,
                            exact_max_n=exact_max_n)
        for row in comparisons
    ]
    for row,limits in zip(comparisons,resolution):
        row["exact_p_resolution_floor"]=limits["minimal_two_sided_exact_p"]
        row["possible_nominal_p_under_005"]=limits["nominal_significance_possible"]
        row["possible_first_holm_rejection_under_005"]=limits[
            "holm_any_rejection_possible"]
        row["possible_estimator_holm_rejection_under_005"]=limits[
            "estimator_holm_any_rejection_possible"]
    return {
        "schema":"drift-bgd-multi-treatment-multitest-v1",
        "control":control,"treatments":list(treatments),
        "metrics":list(metrics),"hypothesis_family_size":m,
        "comparisons":comparisons,"missing_pairs":omissions,
        "allow_incomplete_pairs":allow_incomplete_pairs,
        "signflip_resolution_audit":{
            "alpha":.05,"hypothesis_family_size":m,
            "smallest_p_resolution":min(
                x["minimal_two_sided_exact_p"] for x in resolution),
            "smallest_first_holm_adjusted_p":min(
                x["minimal_first_holm_adjusted_p"] for x in resolution),
            "smallest_estimator_first_holm_adjusted_p":min(
                x["minimal_estimator_first_holm_adjusted_p"] for x in resolution),
            "any_contrast_estimator_holm_rejection_feasible":any(
                x["estimator_holm_any_rejection_possible"] for x in resolution),
            "any_contrast_first_holm_rejection_feasible":any(
                x["holm_any_rejection_possible"] for x in resolution),
            "minimum_paired_seeds_for_first_holm_005":resolution[0][
                "minimum_pairs_first_holm"],
        },
        "warning":(
            "All prespecified treatment × metric × condition contrasts share "
            "one multiplicity family. Seed-pairing and no-test-set tuning "
            "assumptions still apply; mathematical feasibility is not power."),
    }


def analyze_multitest_csv(
    path: str, output: str, *,
    confirmatory_plan: str | None = None,
    expected_total_jobs: int | None = None,
    expected_pairing_strata: int | None = None,
    required_methods: tuple[str,...] = (
        "none","proposal_constant","proposal_global","proposal_selective"),
    output_root: str | None = None,
    treatments: tuple[str,...] | None = None,
    **kwargs,
) -> dict:
    from pathlib import Path
    evidence={
        "status":"exploratory_csv_without_complete_plan",
        "warning":"No frozen complete plan verified; do not call these results confirmatory.",
    }
    if confirmatory_plan is not None:
        if treatments is not None and (
                set(treatments) | {kwargs.get("control","none")} !=
                set(required_methods)):
            raise ValueError(
                "Confirmatory multi-treatment family must include every "
                "predeclared required method against the named control")
        if expected_total_jobs is None or expected_pairing_strata is None:
            raise ValueError("Confirmatory analysis requires both expected grid counts")
        from .analysis_plan_gate import verify_confirmatory_aggregate
        evidence=verify_confirmatory_aggregate(
            path,plan_path=confirmatory_plan,
            expected_total_jobs=expected_total_jobs,
            expected_pairing_strata=expected_pairing_strata,
            required_methods=required_methods,
            output_root=output_root,
        )
        if kwargs.get("allow_incomplete_pairs",False):
            raise ValueError("Confirmatory analysis cannot allow incomplete pairs")
    elif expected_total_jobs is not None or expected_pairing_strata is not None:
        raise ValueError("Expected grid counts require a frozen confirmatory plan")
    rows=read_aggregates(path)
    if treatments is not None:
        # The single-treatment CLI retains its historical default flag.
        # The explicit list is the sole multiplicity family in this mode.
        kwargs.pop("treatment",None)
        result=paired_multitreatment_inference(rows,treatments=treatments,**kwargs)
    else:
        result=paired_multitest_inference(rows,**kwargs)
    result["evidence_gate"]=evidence
    if confirmatory_plan is not None:
        # A single-contrast family may be what was predeclared, but the report
        # must say which planned methods its multiplicity correction omits.
        tested=set(treatments or (kwargs.get("treatment","proposal_selective"),))
        result["uncorrected_required_methods"]=sorted(
            set(required_methods)-tested-{kwargs.get("control","none")})
    dest=Path(output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as stream:
        stream.write(json.dumps(result,indent=2,sort_keys=True,
                                allow_nan=False)+"\n")
    return result
