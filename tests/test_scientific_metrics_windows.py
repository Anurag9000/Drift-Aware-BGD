"""Adaptation windows and seen-domain continual-learning retention."""
from drift_aware_bgd.metrics import adaptation_delay_metrics, evaluate_retention

def test_onset_step_is_first_changed_observation():
    rows=[{"step":0,"accuracies":[.8,.1]},
          {"step":10,"accuracies":[.7,.2]},
          {"step":11,"accuracies":[.7,.7]},
          {"step":12,"accuracies":[.7,.7]}]
    events=[{"index":0,"from_domain":0,"to_domain":1,"start":10,"end":10}]
    actual=adaptation_delay_metrics(rows,events,{1:.7})["events"][0]
    assert actual["status"]=="attained"
    assert actual["onset"]==11 and actual["adaptation_delay"]==0

def test_later_shift_cannot_rescue_previous_failed_adaptation():
    rows=[{"step":0,"accuracies":[.8,.1]},
          {"step":10,"accuracies":[.7,.2]},
          {"step":15,"accuracies":[.6,.3]},
          {"step":20,"accuracies":[.5,.4]},
          {"step":25,"accuracies":[.2,.8]},
          {"step":30,"accuracies":[.2,.9]}]
    changes=[{"index":0,"from_domain":0,"to_domain":1,"start":10,"end":11},
             {"index":1,"from_domain":1,"to_domain":0,"start":20,"end":21}]
    actual=adaptation_delay_metrics(rows,changes,{0:.9,1:.7},consecutive=2)["events"][0]
    assert actual["status"]=="right_censored"
    assert actual["window_end"]==20 and actual["adaptation_delay"] is None
    assert actual["observed_followup_steps"]==10

def test_prior_competence_not_new_adaptation():
    rows=[{"step":0,"accuracies":[.8,.8]},
          {"step":10,"accuracies":[.7,.8]},
          {"step":15,"accuracies":[.6,.8]}]
    event=[{"index":0,"from_domain":0,"to_domain":1,"start":10,"end":10}]
    actual=adaptation_delay_metrics(rows,event,{1:.7})["events"][0]
    assert actual["status"]=="already_at_target"
    assert actual["adaptation_delay"] is None
    assert not actual["right_censored"]

def test_unseen_domains_not_averaged_as_seen():
    rows=[{"step":0,"accuracies":[.1,.9,.9]},
          {"step":4,"accuracies":[.8,.8,.8]},
          {"step":8,"accuracies":[.7,.95,.95]}]
    r=evaluate_retention(rows,[4,None,None],3)
    assert r["acquired_domains"]==[0] and r["unseen_domains"]==[1,2]
    assert r["final_mean_accuracy"]==.7
    assert r["final_mean_accuracy_all_domains"]>r["final_mean_accuracy"]
    assert r["mean_final_forgetting"] is None

def test_historical_domains_follow_actual_first_exposure():
    rows=[{"step":0,"accuracies":[.1,.1,.1]},
          {"step":2,"accuracies":[.8,.2,.2]},
          {"step":4,"accuracies":[.6,.2,.9]},
          {"step":6,"accuracies":[.3,.9,.8]},
          {"step":8,"accuracies":[.2,.7,.6]}]
    r=evaluate_retention(rows,[2,6,4],3)
    assert r["latest_acquired_domain"]==1
    assert r["historical_domain_ids"]==[0,2]
