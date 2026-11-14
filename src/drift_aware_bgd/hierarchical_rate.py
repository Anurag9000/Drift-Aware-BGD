"""Strictly stratified hierarchical drift-rate response analysis (MixedLM).

The unit of replication is an independent model/stream seed, not a
minibatch. Rates are transformed as log(1+R). No missing factorial cells
are imputed or omitted, and no tuning is performed on these results.

statsmodels is an optional analysis dependency and must be installed
explicitly before this analysis can run.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import warnings

from .analysis import read_aggregates, METRICS
from .paired_multitest import adjusted_pvalues


def _requirements(methods,metrics,rates,severities,seeds):
    collections={
        "method":tuple(methods),"metric":tuple(metrics),
        "rate":tuple(rates),"severity":tuple(severities),
        "seed":tuple(seeds)}
    for name,values in collections.items():
        if not values or len(values)!=len(set(values)):
            raise ValueError(f"RQ1 mixed effects requires distinct nonempty {name} levels")
    if any(not isinstance(m,str) or
           re.fullmatch(r"[A-Za-z0-9_]+",m) is None for m in methods):
        raise ValueError("Unsafe or invalid method labels")
    if "none" not in methods:
        raise ValueError("The predeclared none-BGD reference must be in every RQ1 design")
    if any(m not in METRICS for m in metrics):
        raise ValueError("Unregistered RQ1 outcome metric")
    if any(isinstance(r,bool) or not isinstance(r,int) or r<0 for r in rates):
        raise ValueError("Drift-duration levels must be nonnegative integers")
    if any(not isinstance(x,str) or not x for x in severities):
        raise ValueError("Invalid severity factor")
    if any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in seeds):
        raise ValueError("Seed factor must use nonnegative integer IDs")
    return collections


def _source(row):
    fields=("training_seed","transformation_seed",
            "dataset_fingerprint_sha256")
    values=tuple(str(row.get(k,"")) for k in fields)
    if any(not x or x=="None" for x in values):
        raise ValueError("RQ1 hierarchical inference requires source/data fingerprints")
    return values


def _cells(rows,*,methods,metrics,rates,severities,seeds):
    from itertools import product
    allowed_methods=set(methods)
    keys=defaultdict(dict)
    sources={}
    for row in rows:
        method=row.get("method")
        if method not in allowed_methods:
            continue
        protocol=row.get("rate_severity_protocol_sha256")
        split=row.get("evaluation_split")
        if (not isinstance(protocol,str) or len(protocol)!=64 or
                any(c not in "0123456789abcdef" for c in protocol)):
            raise ValueError("Missing cross-rate/severity scientific protocol SHA256")
        if split not in {"test","validation"}:
            raise ValueError("RQ1 hierarchical analysis requires explicit evaluation split")
        seed=int(row["seed"])
        rate=int(row["R"])
        severity=str(row["severity"])
        if (seed not in seeds or rate not in rates or
                severity not in severities):
            raise ValueError("RQ1 aggregate contains unregistered experimental factor")
        protocol_key=(protocol,split)
        key=(seed,rate,severity,method)
        if key in keys[protocol_key]:
            raise ValueError("Duplicate RQ1 rate/severity/method/seed job")
        values={}
        for metric in metrics:
            raw=row.get(metric)
            if raw is None or raw in ("","None"):
                raise ValueError("RQ1 mixed model cannot omit any outcome observation")
            try:
                number=float(raw)
            except (TypeError,ValueError) as exc:
                raise ValueError("Non-numeric RQ1 outcome") from exc
            if not math.isfinite(number):
                raise ValueError("Nonfinite RQ1 outcome")
            values[metric]=number
        keys[protocol_key][key]=values
        matched=(protocol_key,seed,rate,severity)
        src=_source(row)
        if matched in sources and sources[matched]!=src:
            raise ValueError("RQ1 methods used unequal dataset or RNG source streams")
        sources[matched]=src
    if not keys:
        raise ValueError("No requested RQ1 methods found")
    complete=set(product(seeds,rates,severities,methods))
    for group,cells in keys.items():
        missing=complete-set(cells)
        if missing:
            example=sorted(missing)[:4]
            raise ValueError(
                f"Incomplete RQ1 factorial for protocol {group}: "
                f"{len(missing)} missing cells, examples {example}")
        if set(cells)!=complete:
            raise ValueError("Unregistered extra RQ1 factorial cells")
    return keys


def hierarchical_rq1(
    rows: list[dict], *,
    methods: tuple[str,...]=("none","proposal_selective"),
    metrics: tuple[str,...]=("prequential_nll","final_mean_accuracy"),
    rates: tuple[int,...]=(0,50,200,800,3200),
    severities: tuple[str,...]=("mild","medium","strong"),
    seeds: tuple[int,...]=(41,42,43,44,45),
    severity_interactions: bool=True,
) -> dict:
    """Fit ML mixed-effects rate response with random model/stream seed intercept.

    A failed/singular/nonconverged likelihood fit is REPORTED as failed,
    never represented as significant evidence. Fixed-effect p-values are
    explicitly model-based and multiplicity-adjusted over all fits.
    """
    _requirements(methods,metrics,rates,severities,seeds)
    if len(seeds)<4:
        raise ValueError("Random-seed mixed-effects model needs >=4 independent groups")
    if len(rates)<3:
        raise ValueError("Mixed rate-response needs >=3 distinct drift rates")
    if len(severities)<2 or len(methods)<2:
        raise ValueError("RQ1 hierarchy requires >=2 methods and severities")
    cells=_cells(rows,methods=methods,metrics=metrics,
                 rates=rates,severities=severities,seeds=seeds)
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError as exc:
        raise ImportError("Install the optional 'stats' dependencies to fit MixedLM") from exc
    result_models=[]
    to_adjust=[]
    for (protocol,split),observations in sorted(cells.items()):
        for metric in metrics:
            data=[
                {"seed":str(seed),"rate":rate,"log_rate":math.log1p(rate),
                 "severity":severity,"method":method,
                 "outcome":values[metric]}
                for (seed,rate,severity,method),values in sorted(observations.items())
            ]
            frame=pd.DataFrame(data)
            # Explicitly preserve none as baseline and control severity order.
            frame["method"]=pd.Categorical(frame["method"],categories=list(methods))
            frame["severity"]=pd.Categorical(frame["severity"],
                                               categories=list(severities))
            formula="outcome ~ C(method, Treatment(reference='none'))*log_rate"
            if severity_interactions:
                formula+="*C(severity)"
            else:
                formula+="+C(severity)"
            report={
                "protocol_sha256":protocol,"evaluation_split":split,
                "metric":metric,"methods":list(methods),"rates":list(rates),
                "severities":list(severities),"seeds":list(seeds),
                "n_observations":len(data),"n_independent_seed_groups":len(seeds),
                "model":"Gaussian mixed-effects ML with seed random intercept",
                "formula":formula,
                "status":"not_fit",
                "coefficients":[],"predicted_method_effects":[],
                "warnings":[],
            }
            local_tests=[]
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fitted=smf.mixedlm(
                        formula,data=frame,groups=frame["seed"],
                        re_formula="1").fit(
                            reml=False,method="lbfgs",maxiter=1500,disp=False)
                report["warnings"]=[str(x.message) for x in caught]
                if not fitted.converged:
                    raise ValueError("MixedLM did not converge")
                fixed=dict(fitted.fe_params)
                fixed_names=list(fixed)
                confidence=fitted.conf_int()
                for name in fixed_names:
                    estimate=float(fixed[name])
                    lower,upper=[float(x) for x in confidence.loc[name]]
                    p_value=float(fitted.pvalues[name])
                    if any(not math.isfinite(x) for x in (
                            estimate,lower,upper,p_value)):
                        raise ValueError("MixedLM produced nonfinite coefficient inference")
                    # Report intercept/severity controls as estimates, but do
                    # not put nuisance intercept into the scientific hypothesis family.
                    substantive=(name!="Intercept" and
                                 ("log_rate" in name or "method" in name))
                    term={
                        "term":name,"estimate":estimate,
                        "wald_p_value":p_value,
                        "wald_95_lower":lower,"wald_95_upper":upper,
                        "predeclared_hypothesis":substantive,
                    }
                    report["coefficients"].append(term)
                    if substantive:
                        local_tests.append(term)
                predictions=[]
                for severity in severities:
                    for rate in rates:
                        controls=frame.iloc[:0].copy()
                        # fit.predict is population-level fixed effects;
                        # seed-specific random intercept is not added.
                        controls=pd.DataFrame([
                            {"method":m,"log_rate":math.log1p(rate),
                             "severity":severity} for m in methods])
                        controls["method"]=pd.Categorical(
                            controls["method"],categories=list(methods))
                        controls["severity"]=pd.Categorical(
                            controls["severity"],categories=list(severities))
                        estimates=fitted.predict(controls).tolist()
                        reference=estimates[methods.index("none")]
                        for method,value in zip(methods,estimates):
                            if not math.isfinite(float(value)):
                                raise ValueError("Nonfinite MixedLM prediction")
                            predictions.append({
                                "severity":severity,"R":rate,
                                "method":method,
                                "population_expected_metric":float(value),
                                "effect_minus_none":float(value-reference),
                            })
                report["predicted_method_effects"]=predictions
                report["random_intercept_variance"]=float(
                    fitted.cov_re.iloc[0,0])
                report["residual_variance"]=float(fitted.scale)
                if (report["random_intercept_variance"]<0 or
                        report["residual_variance"]<=0 or
                        any(not math.isfinite(x) for x in
                            (report["random_intercept_variance"],
                             report["residual_variance"]))):
                    raise ValueError("Degenerate mixed-model covariance")
                report["status"]="converged"
                to_adjust.extend(local_tests)
            except (ValueError,RuntimeError,ArithmeticError,
                    OverflowError,ZeroDivisionError) as exc:
                report["status"]="fit_failed"
                report["error"]=str(exc)
                report["coefficients"]=[]
                report["predicted_method_effects"]=[]
            result_models.append(report)
    # Apply p-value multiplicity adjustment across all valid,
    # predeclared methodological terms across all protocols and metrics.
    p=[row["wald_p_value"] for row in to_adjust]
    for correction,field in (("bh","bh_adjusted_q"),("holm","holm_adjusted_p")):
        adjusted=adjusted_pvalues(p,method=correction)
        for row,val in zip(to_adjust,adjusted):
            row[field]=val
    return {
        "schema":"drift-bgd-hierarchical-rq1-v1",
        "outcome_metrics":list(metrics),"rates":list(rates),
        "severities":list(severities),"methods":list(methods),
        "random_effect":"seed random intercept",
        "rate_transform":"log(1 + R_minibatches)",
        "factorial_missing_cells":0,
        "model_count":len(result_models),
        "converged_count":sum(m["status"]=="converged" for m in result_models),
        "statistical_family_size":len(to_adjust),
        "models":result_models,
        "caveats":[
            "Five seeds yield low power and unstable random-effects uncertainty",
            "Wald p-values assume Gaussian likelihood and correct random-effects structure",
            "Holm/BH correct only the predeclared model terms in this report",
            "Convergence and full-factorial completeness are not evidence of causal novelty",
            "Do not select models or hyperparameters from confirmatory test results",
        ],
    }


def export_hierarchical_rq1(csv_path: str,output: str,**kwargs) -> dict:
    result=hierarchical_rq1(read_aggregates(csv_path),**kwargs)
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,
                           allow_nan=False)+"\n")
    return result
