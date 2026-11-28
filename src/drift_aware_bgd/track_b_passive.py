"""Independent, no-feedback replay of the original three-signal detector.

No detector decision may read evaluator truth. Threshold selection only uses
the declared disjoint stationary threshold cohort, never a drift audit.
"""
from __future__ import annotations
from dataclasses import replace
import math
import statistics
import numpy as np
from .config import RunConfig
from .proposal_detector import ThreeSignalCUSUM
from .proposal_thresholds import fit_disjoint_cusum_thresholds,replay_stationary_alarm_rate
from .metrics import detection_metrics,stable_false_alarm_rate
from .schedule import make_schedule


def validate_records(records,role):
    if not records:raise ValueError("Missing "+role+" records")
    result=[]
    for r in records:
        cfg=RunConfig.from_dict(r["manifest"]["config"])
        if cfg.diffusion.mode!="none" or cfg.detector.enabled or cfg.detector.mode!="proposal_cusum":
            raise ValueError("Non-passive diagnostic source")
        if not r["audit"]["valid"] or r["manifest"]["evaluation_split"]!="validation":
            raise ValueError("Invalid diagnostic source")
        if role!="drift_audit" and cfg.stream.scenario!="stationary":
            raise ValueError("Calibration source is not stationary")
        rows=r["signals"]
        if len(rows)!=cfg.stream.total_steps or [x["step"] for x in rows]!=list(range(1,len(rows)+1)):
            raise ValueError("Incomplete signal trace")
        # The first lagged values are legitimately unavailable. After warmup
        # require actual complete signals rather than substituting zeros.
        for x in rows[cfg.detector.warmup_steps:]:
            if any(x.get(k) is None or not math.isfinite(float(x[k])) for k in
                   ("prequential_nll","lagged_posterior_kl","lagged_gradient_conflict")):
                raise ValueError("Missing post-warmup causal diagnostic")
        result.append((cfg,r,rows))
    return result


def run_passive(roles):
    fit=validate_records(roles["normalizer_fit"],"normalizer_fit")
    thresh=validate_records(roles["threshold_fit"],"threshold_fit")
    audit=validate_records(roles["stationary_audit"],"stationary_audit")
    drift=validate_records(roles["drift_audit"],"drift_audit")
    if min(len(fit),len(audit))<2 or len(thresh)<3:
        raise ValueError("Insufficient independent stationary cohorts")
    used=set();fingerprints=set()
    for group in (fit,thresh,audit,drift):
        seeds={c.seed for c,_,_ in group}|{c.stream.training_seed for c,_,_ in group}
        if used&seeds:raise ValueError("Calibration/audit seeds overlap")
        used|=seeds
        fingerprints|={r["manifest"]["code_fingerprint"] for _,r,_ in group}
    if len(fingerprints)!=1:raise ValueError("Mixed source identities")
    base=fit[0][0]
    for c,r,rows in fit+thresh+audit+drift:
        if c.model!=base.model or c.bgd!=base.bgd or c.stream.name!=base.stream.name or c.stream.batch_size!=base.stream.batch_size:
            raise ValueError("Calibration and audit protocol mismatch")
    values={k:[] for k in ("surprise","kl","conflict")}
    for c,r,rows in fit:
        for x in rows[c.detector.warmup_steps:]:
            for name,key in (("surprise","prequential_nll"),("kl","lagged_posterior_kl"),("conflict","lagged_gradient_conflict")):
                values[name].append(float(x[key]))
    normalizers={}
    for k,arr in values.items():
        center=statistics.median(arr);mad=statistics.median(abs(x-center) for x in arr)
        normalizers[k]={"median":center,"mad":mad,"scale_floor":max(1e-6,abs(center)*1e-3)}
    report={"schema":"track-b-passive-audit-v1","normalizers":normalizers,
            "roles":{k:[r["job_id"] for r in arr] for k,arr in roles.items()},
            "source_fingerprint":next(iter(fingerprints)),"policies":{},
            "interpretation":"Common false-alarm ceilings, not assumed equality of realized alarm rates; rate proxy is not population TV"}
    for name,w,instant in (("surprise",(1.,0.,0.),False),("surprise_kl",(.5,.5,0.),False),
                           ("surprise_conflict",(.5,0.,.5),False),("full",(.5,.25,.25),False),
                           ("immediate_surprise",(1.,0.,0.),True),("immediate_full",(.5,.25,.25),True)):
        dc=replace(base.detector,mode="proposal_cusum",enabled=False,calibration=None,
                   cusum_weights=w,cusum_instantaneous=instant)
        try:
            selected=fit_disjoint_cusum_thresholds([x[2] for x in thresh],normalizers,dc)
            sel=selected["selected"]
            policy=replace(dc,enabled=True,calibration=normalizers,cusum_kappa=sel["cusum_kappa"],
                           cusum_low=sel["cusum_low"],cusum_high=sel["cusum_high"])
            stationary=[{"job_id":r["job_id"],**replay_stationary_alarm_rate(rows,policy)}
                        for c,r,rows in audit]
            count=sum(x["alarms"] for x in stationary);n=sum(x["eligible_steps"] for x in stationary)
            fpr=count*1000/n
            active=sum(x["active_steps"] for x in stationary)/n
            results=[]
            for c,r,rows in drift:
                detector=ThreeSignalCUSUM(policy);alarms=[];rate=[]
                # Commit alarm sequence solely from causal observations.
                for x in rows:
                    detector.last_kl=x["lagged_posterior_kl"];detector.last_conflict=x["lagged_gradient_conflict"]
                    response=detector.observe(float(x["prequential_nll"]))
                    if response.alarm:alarms.append(x["step"])
                    rate.append(float(response.rate_proxy))
                transitions=make_schedule(c.stream).transitions()
                truth=np.array([x["true_drift_rate_proxy"] for x in r["environment"]],dtype=float)
                from scipy.stats import spearmanr
                corr=None if np.std(rate)==0 or np.std(truth)==0 else float(spearmanr(rate,truth).statistic)
                if corr is not None and not math.isfinite(corr):corr=None
                results.append({"job_id":r["job_id"],"seed":c.seed,"R":c.stream.transition_steps,
                                "spearman_rate_proxy":corr,**detection_metrics(alarms,transitions,len(rows))})
            report["policies"][name]={"status":"evaluated","stationary_gate_passed":fpr<=1. and active<=.05,
                "stationary_false_alarms_per_1000":fpr,"stationary_active_fraction":active,
                "thresholds":selected,"stationary":stationary,"drift":results}
        except (ValueError,FloatingPointError) as e:
            report["policies"][name]={"status":"inconclusive","reason":str(e)}
    return report
