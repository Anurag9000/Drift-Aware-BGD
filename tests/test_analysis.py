import pytest
from drift_aware_bgd.metrics import adaptation_delay_metrics, recurrence_metrics
from drift_aware_bgd.analysis import paired_effects, pareto_front

def test_censored_adaptation():
    rows=[{"step":0,"accuracies":[.8,.1]},
          {"step":5,"accuracies":[.7,.3]},
          {"step":10,"accuracies":[.6,.6]},
          {"step":15,"accuracies":[.6,.7]}]
    event=[{"index":0,"from_domain":0,"to_domain":1,"start":5,"end":10}]
    assert adaptation_delay_metrics(rows,event,None)["status"]=="unavailable"
    x=adaptation_delay_metrics(rows,event,{1:.9})
    assert x["events"][0]["right_censored"]
    y=adaptation_delay_metrics(rows,event,{1:.6},consecutive=2)
    assert y["events"][0]["adaptation_delay"]==5

def test_paired_effects():
    rows=[]
    for seed in [1,2,3]:
        for method, val in [("none",2.0),("selective",1.0)]:
            rows.append({"severity":"strong","R":"200","seed":str(seed),
                         "method":method,"prequential_nll":str(val),
                         "final_forgetting":str(val/10),
                         "retention_auc":str(1-val/10)})
    effect=paired_effects(rows,bootstrap_samples=200)
    assert len(effect)==1
    assert effect[0]["n_pairs"]==3
    assert effect[0]["paired_mean_difference"]==-1.0
    front=pareto_front(rows)
    assert len(front)==1 and front[0]["method"]=="selective"
