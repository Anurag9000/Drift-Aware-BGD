"""Evaluator-only drift-rate diagnostics under rare or delayed changes.

A correlation over an entire stream can be deceptively high when almost all
updates are stationary. Report transition prevalence, positive-rate ranking
(AP), transition-only correlation and a declared signed lag grid separately.

Positive lag means the detector signal is recorded AFTER the change. A
best-in-grid lag is exploratory post-selection, NOT a causal detection-delay
estimate. Do not compare rates with different truth measures as equivalent.
"""
from __future__ import annotations
import math


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a)!=len(b) or len(a)<3:
        return None
    mean_a=sum(a)/len(a)
    mean_b=sum(b)/len(b)
    ss_a=sum((x-mean_a)**2 for x in a)
    ss_b=sum((y-mean_b)**2 for y in b)
    if ss_a<=1e-24 or ss_b<=1e-24:
        return None
    cov=sum((x-mean_a)*(y-mean_b) for x,y in zip(a,b))
    return max(-1.,min(1.,cov/math.sqrt(ss_a*ss_b)))


def _average_precision(scores: list[float], positive: list[bool]) -> float | None:
    """Threshold-swept average precision with tied scores processed together."""
    count=sum(positive)
    if count==0:
        return None
    ranking=sorted(zip(scores,positive),key=lambda p:-p[0])
    tp=fp=0
    area=0.
    i=0
    while i<len(ranking):
        j=i+1
        while j<len(ranking) and ranking[j][0]==ranking[i][0]:
            j+=1
        found=sum(int(y) for _,y in ranking[i:j])
        tp+=found
        fp+=j-i-found
        area += found/count * tp/(tp+fp)
        i=j
    return area


def rate_response_diagnostics(
    predictions: list[dict], environment: list[dict], *,
    truth_key: str = "true_drift_rate_proxy",
    measure_key: str = "truth_measure",
    max_lag: int = 16,
    positive_epsilon: float = 1e-12,
) -> dict:
    """Return signed-lag and class-imbalance-aware rate-tracking diagnostics."""
    if (isinstance(max_lag,bool) or not isinstance(max_lag,int) or max_lag<0):
        raise ValueError("max_lag must be a nonnegative integer")
    if (isinstance(positive_epsilon,bool) or
            not isinstance(positive_epsilon,(int,float)) or
            not math.isfinite(positive_epsilon) or positive_epsilon<0):
        raise ValueError("positive_epsilon must be nonnegative and finite")
    if len(predictions)!=len(environment) or len(predictions)<1:
        return {"status":"unavailable","reason":"missing_or_misaligned_trace"}
    measures={row.get(measure_key) for row in environment}
    if len(measures)!=1 or next(iter(measures)) in (None,""):
        return {"status":"unavailable","reason":"mixed_or_missing_truth_measure"}
    measure=next(iter(measures))
    truths=[]
    estimates=[]
    for record,env in zip(predictions,environment):
        truth=env.get(truth_key)
        if truth is None:
            return {"status":"unavailable","reason":"missing_exact_truth"}
        signal=record.get("rate_proxy")
        if (isinstance(truth,bool) or not isinstance(truth,(int,float)) or
                not math.isfinite(truth) or truth<0):
            raise ValueError("Nonfinite or negative evaluator truth rate")
        if (isinstance(signal,bool) or not isinstance(signal,(int,float)) or
                not math.isfinite(signal) or signal<0):
            raise ValueError("Nonfinite or negative predicted drift-rate proxy")
        truths.append(float(truth))
        estimates.append(float(signal))
    positive=[x>positive_epsilon for x in truths]
    n_positive=sum(positive)
    stable=[y for y,flag in zip(estimates,positive) if not flag]
    changing_truth=[x for x,flag in zip(truths,positive) if flag]
    changing_signal=[y for y,flag in zip(estimates,positive) if flag]
    lagged=[]
    n=len(truths)
    for lag in range(-min(max_lag,n-1),min(max_lag,n-1)+1):
        if lag<0:
            a=truths[-lag:]
            b=estimates[:n+lag]
        elif lag>0:
            a=truths[:n-lag]
            b=estimates[lag:]
        else:
            a,b=truths,estimates
        lagged.append({
            "lag_batches":lag,
            "correlation":_pearson(a,b),
            "paired_updates":len(a),
        })
    available=[x for x in lagged if x["correlation"] is not None]
    peak=max(available,key=lambda x:(x["correlation"],-abs(x["lag_batches"]))) if available else None
    return {
        "status":"stationary" if not n_positive else "ok",
        "truth_measure":measure,
        "n_updates":n,"positive_truth_updates":n_positive,
        "positive_truth_fraction":n_positive/n,
        "random_ranking_ap_baseline":n_positive/n if n_positive else None,
        "average_precision":_average_precision(estimates,positive),
        "stationary_proxy_mean":sum(stable)/len(stable) if stable else None,
        "positive_proxy_mean":sum(changing_signal)/n_positive if n_positive else None,
        "positive_only_correlation":_pearson(changing_truth,changing_signal),
        "signed_lag_correlations":lagged,
        "highest_exploratory_correlation_lag":(
            peak["lag_batches"] if peak is not None else None),
        "highest_exploratory_correlation":(
            peak["correlation"] if peak is not None else None),
        "declared_max_lag":max_lag,"positive_epsilon":positive_epsilon,
        "interpretation":(
            "Positive lag: rate proxy follows truth. Negative lag: rate proxy "
            "precedes truth. Lag selection is exploratory; no hidden truth "
            "enters the learner. AP baseline is rate-change prevalence."),
    }
