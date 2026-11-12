"""Independent completed-run VBS cross-artifact checks, no MNIST needed."""
from copy import deepcopy
from types import SimpleNamespace
from drift_aware_bgd.vbs_result_audit import audit_final_vbs_artifacts


def fixture():
    cfg=SimpleNamespace(stream=SimpleNamespace(total_steps=3,num_domains=2,max_eval_examples=8),
                        vbs=SimpleNamespace(beam_size=2,decision_history_limit=3,predict_mc=2))
    rows=[{"step":1,"prequential_nll":0.2}, {"step":2,"prequential_nll":0.3},
          {"step":3,"prequential_nll":0.4,"beam_size":2,
           "beam_log_scores":[-0.4,-1.1],"beam_last_jump":[0,1],
           "top_decisions":[0,1,0], "change_probability":0.3318122278318339}]
    ckpt={"neural_vbs":{"steps":3,"hypotheses":[
        {"log_score":-0.4,"decisions":[0,1,0]},
        {"log_score":-1.1,"decisions":[0,0,1]}],
        "compute":{"evaluation_forwards":8}},
        "stream":{"cursor":3},"eval_split":"validation"}
    summ={"num_hypotheses":2,"mean_prequential_nll":0.3,
          "known_task_oracle":False,"evaluation_forwards":8,
          "heldout":[{"domain":0,"accuracy":0.5,"nll":1.0,"examples":8},
                     {"domain":1,"accuracy":0.25,"nll":2.0,"examples":8}]}
    manifest={"eval_split":"validation"}
    return summ,rows,ckpt,cfg,manifest


def reasons(change):
    v=deepcopy(fixture())
    change(v)
    return audit_final_vbs_artifacts(*v)


def test_valid_artifacts_pass():
    import math
    v=list(fixture())
    v[1][-1]["change_probability"]=1/(1+math.exp(0.7))
    assert audit_final_vbs_artifacts(*v)==[]


def test_summary_beam_not_matching_checkpoint_fails():
    assert any("beam/cursor" in x for x in reasons(lambda v: v[0].update(num_hypotheses=1)))


def test_checkpoint_beam_not_matching_final_trace_fails():
    assert any("beam differs" in x for x in reasons(lambda v: v[2]["neural_vbs"]["hypotheses"][0].update(log_score=-0.2)))


def test_last_decision_rewrite_detected():
    assert any("beam differs" in x for x in reasons(lambda v: v[1][-1].update(top_decisions=[1,1,1])))


def test_mean_nll_must_match_trace():
    assert any("mean prequential" in x for x in reasons(lambda v: v[0].update(mean_prequential_nll=0.2)))


def test_heldout_accuracy_and_nll_bounds():
    for bad in [float('nan'),-0.1,1.01]:
        assert any("invalid metric" in x for x in reasons(lambda v: v[0]["heldout"][0].update(accuracy=bad)))
    assert any("invalid metric" in x for x in reasons(lambda v: v[0]["heldout"][0].update(nll=float('inf'))))


def test_heldout_domain_order_and_examples():
    assert any("identity/order" in x for x in reasons(lambda v: v[0]["heldout"][0].update(domain=1)))
    assert any("sample counts" in x for x in reasons(lambda v: v[0]["heldout"][0].update(examples=7)))
    assert any("invalid metric" in x for x in reasons(lambda v: v[0]["heldout"][0].update(examples=99)))


def test_heldout_compute_budget_must_match():
    assert any("MC-forward" in x for x in reasons(lambda v: v[0].update(evaluation_forwards=6)))


def test_checkpoint_eval_split_and_oracle_flag():
    assert any("split" in x for x in reasons(lambda v: v[2].update(eval_split='test')))
    assert any("oracle" in x for x in reasons(lambda v: v[0].update(known_task_oracle=True)))



def test_exact_replay_comparison_and_plausible_metric_tampering():
    from drift_aware_bgd.vbs_result_audit import compare_replayed_heldout_metrics
    original=[{"domain":0,"accuracy":0.8,"nll":0.534,"examples":5},
              {"domain":1,"accuracy":0.5,"nll":1.35,"examples":5}]
    assert compare_replayed_heldout_metrics(original,deepcopy(original))==[]
    rerun=deepcopy(original)
    rerun[0]["accuracy"]=0.6
    assert any("accuracy" in p for p in compare_replayed_heldout_metrics(original,rerun))
    rerun=deepcopy(original)
    rerun[1]["nll"]=1.34
    assert any("negative-log" in p for p in compare_replayed_heldout_metrics(original,rerun))
    rerun=deepcopy(original)
    rerun[1]["examples"]=4
    assert any("identity" in p for p in compare_replayed_heldout_metrics(original,rerun))
