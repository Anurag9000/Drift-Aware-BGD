"""Neural VBS: posterior branching, independent evaluation RNG and full replay.

Small synthetic CPU jobs; no training task IDs or hidden change indicators.
These tests are NOT evidence of original NeurIPS neural VBS reproduction.
"""
from dataclasses import replace
import argparse
import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from drift_aware_bgd.vbs_neural import NeuralVBS
from drift_aware_bgd.vbs_experiment import (
    VBSRunConfig, VBSParameters, run_vbs_experiment,
    validate_vbs_experiment,
)


def pair():
    torch.manual_seed(17)
    net=nn.Sequential(nn.Linear(4,5),nn.ReLU(),nn.Linear(5,3))
    return copy.deepcopy(net),copy.deepcopy(net)


def learner(net,*,seed=91,beam=2):
    return NeuralVBS(
        net,beam_size=beam,seed=seed,broaden_factor=1.5,
        learning_rate=0.001,beta=0.1,train_steps=1,train_mc=1,
        predict_mc=2,evidence_mc=1)


def samples():
    g=torch.Generator().manual_seed(900)
    x=torch.randn(5,4,generator=g)
    y=torch.tensor([0,1,2,1,0],dtype=torch.long)
    return x,y


def same_hypotheses(a,b):
    assert len(a.hypotheses)==len(b.hypotheses)
    for left,right in zip(a.hypotheses,b.hypotheses):
        assert left.decisions==right.decisions
        assert left.log_score==right.log_score
        for name in left.mean:
            torch.testing.assert_close(
                left.mean[name],right.mean[name],rtol=0,atol=0)
            torch.testing.assert_close(
                left.log_std[name],right.log_std[name],rtol=0,atol=0)


def test_online_neural_hypotheses_branch_and_remain_bounded():
    a,_=pair()
    v=learner(a,beam=2)
    x,y=samples()
    one=v.observe(x,y)
    assert one["step"]==1
    assert one["beam_size"]==1
    assert one["top_decisions"]==[0]
    two=v.observe(x,y)
    assert two["step"]==2
    assert two["beam_size"]==2
    assert 0<=two["change_probability"]<=1
    assert v.training_backwards==3  # first child + two later children
    assert v.evidence_forwards==3
    assert len(v.hypotheses)==2
    assert all(len(h.decisions)==2 for h in v.hypotheses)
    assert all(torch.isfinite(p).all()
               for h in v.hypotheses for p in h.mean.values())


def test_evaluation_rng_does_not_change_future_learning():
    a,b=pair()
    left,right=learner(a),learner(b)
    x,y=samples()
    left.observe(x,y)
    right.observe(x,y)
    same_hypotheses(left,right)
    for _ in range(3):
        probs=left.predict_probs(x,evaluation=True)
        assert probs.shape==(5,3)
    l=left.observe(x,y)
    r=right.observe(x,y)
    assert l["prequential_nll"]==r["prequential_nll"]
    assert l["prequential_accuracy"]==r["prequential_accuracy"]
    same_hypotheses(left,right)
    assert left.pred_rng.get_state().equal(right.pred_rng.get_state())
    assert not left.eval_rng.get_state().equal(right.eval_rng.get_state())


def test_neural_full_beam_checkpoint_matches_uninterrupted():
    a,b=pair()
    left=learner(a,seed=105)
    right=learner(b,seed=105)
    x,y=samples()
    for _ in range(2):
        left.observe(x,y)
    saved=copy.deepcopy(left.state_dict())
    right.load_state_dict(saved)
    same_hypotheses(left,right)
    for _ in range(2):
        l=left.observe(x,y)
        r=right.observe(x,y)
        assert l==r
    same_hypotheses(left,right)
    assert left.train_rng.get_state().equal(right.train_rng.get_state())
    assert left.pred_rng.get_state().equal(right.pred_rng.get_state())


def test_wrong_neural_architecture_and_corruption_are_rejected():
    a,_=pair()
    base=learner(a)
    x,y=samples()
    base.observe(x,y)
    ck=copy.deepcopy(base.state_dict())
    different=learner(nn.Linear(4,3))
    with pytest.raises(ValueError,match="architecture mismatch"):
        different.load_state_dict(ck)
    tampered=copy.deepcopy(ck)
    name=next(iter(tampered["hypotheses"][0]["mean"]))
    tampered["hypotheses"][0]["mean"][name][0,0]=float("nan")
    before=base.state_dict()
    kept=argparse.Namespace(hypotheses=copy.deepcopy(base.hypotheses))
    with pytest.raises(ValueError,match="nonfinite"):
        base.load_state_dict(tampered)
    assert before["steps"]==base.steps
    same_hypotheses(kept,base)


def tiny_cfg(path):
    base=VBSRunConfig()
    return replace(base,
        model=replace(base.model,hidden_dim=4),
        stream=replace(base.stream,name="synthetic",scenario="balanced",
                       num_domains=2,total_steps=4,batch_size=4,
                       transition_steps=0,validation_size=0,
                       max_eval_examples=8),
        vbs=replace(base.vbs,beam_size=2,train_mc=1,predict_mc=1,
                    evidence_mc=1,train_steps=1),
        device="cpu",output_dir=str(path),checkpoint_interval=2)


def test_neural_vbs_end_to_end_synthetic_and_validator(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"full")
        cfg.validate()
        report=run_vbs_experiment(cfg,eval_split="validation")
        assert report["status"]=="completed"
        assert report["method"]=="vbs_neural_experimental"
        assert report["source_author_neural_reproduction"] is False
        assert report["known_task_oracle"] is False
        assert report["completed_steps"]==4
        assert report["training_backwards"]>=4
        assert len(report["heldout"])==2
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert verdict["valid"],verdict
        records=[json.loads(line) for line in (
            Path(cfg.output_dir)/"vbs_prequential.jsonl").read_text().splitlines()]
        assert len(records)==4
        assert all("source_domain" not in r and "task_id" not in r for r in records)
        assert all(len(r["top_decisions"])==r["step"] for r in records)
    finally:
        torch.set_num_threads(old_threads)


def test_neural_vbs_interrupted_run_replays_identically(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        resumed=tiny_cfg(tmp_path/"resumed")
        control=replace(resumed,output_dir=str(tmp_path/"control"))
        first=run_vbs_experiment(resumed,stop_after=2)
        assert first["status"]=="partial"
        assert not validate_vbs_experiment(resumed.output_dir)["valid"]
        after=run_vbs_experiment(resumed,resume=True)
        full=run_vbs_experiment(control)
        assert after["status"]==full["status"]=="completed"
        assert validate_vbs_experiment(resumed.output_dir)["valid"]
        assert validate_vbs_experiment(control.output_dir)["valid"]
        for path in ("vbs_prequential.jsonl","vbs_environment_truth.jsonl"):
            assert ((Path(resumed.output_dir)/path).read_bytes() ==
                    (Path(control.output_dir)/path).read_bytes())
        a=torch.load(Path(resumed.output_dir)/"vbs_checkpoint.pt",
                     map_location="cpu",weights_only=False)["neural_vbs"]
        b=torch.load(Path(control.output_dir)/"vbs_checkpoint.pt",
                     map_location="cpu",weights_only=False)["neural_vbs"]
        for left,right in zip(a["hypotheses"],b["hypotheses"]):
            assert left["decisions"]==right["decisions"]
            assert left["log_score"]==right["log_score"]
            for name in left["mean"]:
                torch.testing.assert_close(
                    left["mean"][name],right["mean"][name],rtol=0,atol=0)
                torch.testing.assert_close(
                    left["log_std"][name],right["log_std"][name],
                    rtol=0,atol=0)
    finally:
        torch.set_num_threads(old_threads)


def test_validator_rejects_hidden_truth_leak_in_prequential_trace(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"run")
        run_vbs_experiment(cfg)
        file=Path(cfg.output_dir)/"vbs_prequential.jsonl"
        rows=[json.loads(x) for x in file.read_text().splitlines()]
        rows[1]["source_domain"]=3
        file.write_text("\n".join(json.dumps(x) for x in rows)+"\n")
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert not verdict["valid"]
        assert any("hidden environment" in x for x in verdict["problems"])
    finally:
        torch.set_num_threads(old_threads)


def test_vbs_config_rejects_wrong_scientific_identity(tmp_path):
    cfg=tiny_cfg(tmp_path/"run")
    with pytest.raises(ValueError,match="Unknown neural VBS config keys"):
        VBSRunConfig.from_dict({"unrecognized":True})
    with pytest.raises(ValueError,match="BGD original-paper sampler"):
        replace(cfg,stream=replace(cfg.stream,scenario="paper_profile")).validate()
    with pytest.raises(ValueError,match="beam exceeds"):
        replace(cfg,vbs=replace(cfg.vbs,beam_size=9)).validate()



def test_training_backwards_count_real_autograd_calls_not_mc_samples():
    net,_=pair()
    model=NeuralVBS(net,beam_size=2,seed=23,
                    broaden_factor=1.5,learning_rate=0.001,beta=0.1,
                    train_steps=2,train_mc=3,predict_mc=1,evidence_mc=1)
    x,y=samples()
    model.observe(x,y)
    assert model.training_backwards==2
    assert model.training_forwards==6
    model.observe(x,y)
    # Two children for each of one prior hypothesis; 2 more updates per child.
    assert model.training_backwards==6
    assert model.training_forwards==18



def test_validator_detects_plausible_numeric_trace_tampering(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"valid")
        run_vbs_experiment(cfg)
        assert validate_vbs_experiment(cfg.output_dir)["valid"]
        path=Path(cfg.output_dir)/"vbs_prequential.jsonl"
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["prequential_nll"]+=0.001  # still finite/positive; no schema error
        path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert not verdict["valid"]
        assert any("SHA256 mismatch" in p for p in verdict["problems"])
    finally:
        torch.set_num_threads(old_threads)


def test_validator_detects_altered_checkpoint_file_bytes(tmp_path):
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"valid")
        run_vbs_experiment(cfg)
        checkpoint=Path(cfg.output_dir)/"vbs_checkpoint.pt"
        with checkpoint.open("ab") as handle:
            handle.write(b"tampered")
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert not verdict["valid"]
        assert any("vbs_checkpoint.pt" in p for p in verdict["problems"])
    finally:
        torch.set_num_threads(old_threads)



def test_vcl_style_no_jump_control_when_broadening_is_one():
    a,_=pair()
    model=NeuralVBS(a,beam_size=4,seed=83,broaden_factor=1.0,
                    learning_rate=0.001,beta=0.1,train_steps=1,
                    train_mc=1,predict_mc=1,evidence_mc=1)
    x,y=samples()
    for step in range(1,5):
        record=model.observe(x,y)
        assert record["step"]==step
        assert record["beam_size"]==1
        assert record["change_probability"]==0
        assert record["top_decisions"]==[0]*step
    assert model.training_backwards==4
    assert model.evidence_forwards==4



def test_neural_vbs_decisions_are_bounded_and_checkpoint_replays_suffix():
    a,b=pair()
    left=NeuralVBS(a,seed=61,beam_size=2,broaden_factor=1.5,
                   decision_history_limit=3,train_steps=1,train_mc=1,
                   predict_mc=1,evidence_mc=1,beta=0.1)
    right=NeuralVBS(b,seed=61,beam_size=2,broaden_factor=1.5,
                    decision_history_limit=3,train_steps=1,train_mc=1,
                    predict_mc=1,evidence_mc=1,beta=0.1)
    x,y=samples()
    for step in range(1,6):
        rec=left.observe(x,y)
        assert len(rec["top_decisions"])==min(step,3)
        assert all(len(h.decisions)<=3 for h in left.hypotheses)
    right.load_state_dict(left.state_dict())
    assert right.steps==5
    same_hypotheses(left,right)
    for step in (6,7):
        a=left.observe(x,y)
        b=right.observe(x,y)
        assert a==b
        assert len(a["top_decisions"])==3
    same_hypotheses(left,right)



def test_online_and_heldout_predictive_mc_budgets_are_disjoint():
    a,_=pair()
    model=learner(a,seed=194,beam=2)
    x,y=samples()
    model.observe(x,y)
    assert model.online_prediction_forwards==2
    assert model.evaluation_forwards==0
    model.predict_probs(x,evaluation=True)
    assert model.online_prediction_forwards==2
    assert model.evaluation_forwards==2
    assert model.prediction_forwards==4
    payload=model.state_dict()
    assert (payload["compute"]["prediction_forwards"] ==
            payload["compute"]["online_prediction_forwards"]+
            payload["compute"]["evaluation_forwards"])



def test_invalid_checkpoint_compute_accounting_fails_without_mutating_beam():
    a,_=pair()
    model=learner(a,seed=205,beam=2)
    x,y=samples()
    model.observe(x,y)
    original=copy.deepcopy(model.state_dict())
    damaged=copy.deepcopy(original)
    damaged["compute"]["evaluation_forwards"]+=1
    with pytest.raises(ValueError,match="prediction-cost split mismatch"):
        model.load_state_dict(damaged)
    assert original["steps"]==model.steps
    assert model.train_rng.get_state().equal(original["rng_train"])
    assert model.pred_rng.get_state().equal(original["rng_predict"])
    assert model.eval_rng.get_state().equal(original["rng_eval"])
    assert model.prediction_forwards==original["compute"]["prediction_forwards"]
    for left,right in zip(model.hypotheses,original["hypotheses"]):
        for name in left.mean:
            torch.testing.assert_close(left.mean[name],right["mean"][name])


def test_checkpoint_parameter_dtype_mismatch_is_rejected():
    a,_=pair()
    model=learner(a,seed=206,beam=2)
    x,y=samples()
    model.observe(x,y)
    damaged=copy.deepcopy(model.state_dict())
    key=next(iter(damaged["hypotheses"][0]["mean"]))
    damaged["hypotheses"][0]["mean"][key]=(
        damaged["hypotheses"][0]["mean"][key].double())
    with pytest.raises(ValueError,match="tensor dtype mismatch"):
        model.load_state_dict(damaged)



def test_beam_auditor_detects_wrong_selection_even_with_rewritten_sha256(tmp_path):
    import hashlib
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"run")
        run_vbs_experiment(cfg)
        assert validate_vbs_experiment(cfg.output_dir)["valid"]
        path=Path(cfg.output_dir)/"vbs_prequential.jsonl"
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows[1]["selected_candidate_indices"])==2
        rows[1]["selected_candidate_indices"].reverse()
        path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
        # Make the document hash self-consistent, so the scientific selection
        # audit cannot rely on a simple stale-checksum rejection.
        summary_path=Path(cfg.output_dir)/"vbs_summary.json"
        summary=json.loads(summary_path.read_text())
        summary["vbs_prequential_sha256"]=hashlib.sha256(
            path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary))
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert not verdict["valid"]
        assert any("causal beam replay" in p for p in verdict["problems"])
    finally:
        torch.set_num_threads(old_threads)



def test_vbs_stagewise_compute_audit_rejects_plausible_false_counts(tmp_path):
    import hashlib
    old_threads=torch.get_num_threads()
    torch.set_num_threads(min(2,old_threads))
    try:
        cfg=tiny_cfg(tmp_path/"run")
        run_vbs_experiment(cfg)
        assert validate_vbs_experiment(cfg.output_dir)["valid"]
        path=Path(cfg.output_dir)/"vbs_prequential.jsonl"
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[2]["candidate_training_forwards"]+=1
        path.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
        summary_path=Path(cfg.output_dir)/"vbs_summary.json"
        summary=json.loads(summary_path.read_text())
        summary["vbs_prequential_sha256"]=hashlib.sha256(
            path.read_bytes()).hexdigest()
        summary_path.write_text(json.dumps(summary))
        verdict=validate_vbs_experiment(cfg.output_dir)
        assert not verdict["valid"]
        assert any("stagewise candidate/MC compute audit" in p
                   for p in verdict["problems"])
    finally:
        torch.set_num_threads(old_threads)



def test_neural_vbs_dataset_fingerprint_detects_modified_training_examples(
        tmp_path,monkeypatch):
    import drift_aware_bgd.vbs_experiment as experiment
    from drift_aware_bgd.data import make_synthetic as original
    cfg=tiny_cfg(tmp_path/"partial")
    partial=experiment.run_vbs_experiment(cfg,stop_after=2)
    assert partial["status"]=="partial"

    def altered(config):
        train,val,test=original(config)
        images,labels=train
        images=images.clone()
        images[0,0,0]=images[0,0,0]^1
        return (images,labels),val,test

    monkeypatch.setattr(experiment,"make_synthetic",altered)
    with pytest.raises(ValueError,match="dataset bytes changed"):
        experiment.run_vbs_experiment(cfg,resume=True)


def test_vbs_dataset_hash_includes_split_order_and_labels():
    from drift_aware_bgd.vbs_experiment import dataset_content_fingerprint
    xs=torch.arange(20,dtype=torch.uint8).reshape(5,2,2)
    ys=torch.arange(5,dtype=torch.long)
    train=(xs,ys)
    valid=(xs[:2].clone(),ys[:2].clone())
    test=(xs[2:].clone(),ys[2:].clone())
    baseline=dataset_content_fingerprint(train,valid,test)
    assert baseline==dataset_content_fingerprint(train,valid,test)
    assert baseline!=dataset_content_fingerprint(train,test,valid)
    changed_labels=ys.clone()
    changed_labels[0]=99
    assert baseline!=dataset_content_fingerprint(
        (xs,changed_labels),valid,test)
    assert baseline!=dataset_content_fingerprint(
        (xs.long(),ys),valid,test)



def test_vbs_partial_resume_refuses_modified_committed_trace_prefix(tmp_path):
    cfg=tiny_cfg(tmp_path/"partial")
    partial=run_vbs_experiment(cfg,stop_after=2)
    assert partial["status"]=="partial"
    path=Path(cfg.output_dir)/"vbs_prequential.jsonl"
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["prequential_nll"]+=0.0001
    path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    with pytest.raises(ValueError,match="committed trace prefix integrity mismatch"):
        run_vbs_experiment(cfg,resume=True)


def test_vbs_partial_resume_refuses_modified_evaluator_truth_prefix(tmp_path):
    cfg=tiny_cfg(tmp_path/"partial")
    partial=run_vbs_experiment(cfg,stop_after=2)
    assert partial["status"]=="partial"
    path=Path(cfg.output_dir)/"vbs_environment_truth.jsonl"
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["phase"]="fabricated"
    path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    with pytest.raises(ValueError,match="committed trace prefix integrity mismatch"):
        run_vbs_experiment(cfg,resume=True)


def test_vbs_resume_discards_only_uncheckpointed_suffix(tmp_path):
    cfg=tiny_cfg(tmp_path/"partial")
    run_vbs_experiment(cfg,stop_after=2)
    path=Path(cfg.output_dir)/"vbs_prequential.jsonl"
    # A crash wrote an uncheckpointed third row after durable step two.
    with path.open("a") as handle:
        handle.write(json.dumps({"step":3,"uncommitted":True})+"\n")
    report=run_vbs_experiment(cfg,resume=True)
    assert report["status"]=="completed"
    assert validate_vbs_experiment(cfg.output_dir)["valid"]
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert len(rows)==4
    assert all("uncommitted" not in row for row in rows)



def test_vbs_resume_recovers_incomplete_uncommitted_jsonl_line(tmp_path):
    cfg=tiny_cfg(tmp_path/"partial")
    run_vbs_experiment(cfg,stop_after=2)
    trace=Path(cfg.output_dir)/"vbs_prequential.jsonl"
    truth=Path(cfg.output_dir)/"vbs_environment_truth.jsonl"
    with trace.open("ab") as file:
        file.write(b'{"step":3, "partial":')
    with truth.open("ab") as file:
        file.write(b'{"step":3, "partial":')
    report=run_vbs_experiment(cfg,resume=True)
    assert report["status"]=="completed"
    assert validate_vbs_experiment(cfg.output_dir)["valid"]
    assert all("partial" not in x for x in
               trace.read_text().splitlines())
    assert all("partial" not in x for x in
               truth.read_text().splitlines())



def test_vbs_model_identity_must_describe_actual_instantiated_mlp(tmp_path):
    cfg=tiny_cfg(tmp_path/"run")
    with pytest.raises(ValueError,match="only modern MNISTMLP"):
        replace(cfg,model=replace(
            cfg.model,source_architecture="original")).validate()
    with pytest.raises(ValueError,match="only modern MNISTMLP"):
        replace(cfg,model=replace(
            cfg.model,initialization="legacy_xavier")).validate()



def test_vbs_original_heldout_metrics_replay_from_saved_rng(tmp_path):
    cfg=tiny_cfg(tmp_path/"run")
    complete=run_vbs_experiment(cfg,eval_split="validation")
    assert complete["status"]=="completed"
    audit=validate_vbs_experiment(cfg.output_dir,replay_heldout=True)
    assert audit["valid"],audit


def test_vbs_replay_detects_forged_plausible_accuracy(tmp_path):
    cfg=tiny_cfg(tmp_path/"run")
    run_vbs_experiment(cfg,eval_split="validation")
    path=Path(cfg.output_dir)/"vbs_summary.json"
    summary=json.loads(path.read_text())
    reported=summary["heldout"][0]["accuracy"]
    summary["heldout"][0]["accuracy"]=(
        0.0 if reported>0.5 else 1.0)
    path.write_text(json.dumps(summary))
    assert validate_vbs_experiment(cfg.output_dir)["valid"]
    replay=validate_vbs_experiment(cfg.output_dir,replay_heldout=True)
    assert not replay["valid"]
    assert any("heldout replay accuracy mismatch" in p
               for p in replay["problems"])


def test_resuming_after_the_final_checkpoint_reproduces_the_report(tmp_path):
    cfg=tiny_cfg(tmp_path/"done")
    first=run_vbs_experiment(cfg,eval_split="validation")
    # Crash window: final checkpoint published, summary not yet written.
    (tmp_path/"done"/"vbs_summary.json").unlink()
    again=run_vbs_experiment(cfg,eval_split="validation",resume=True)
    assert again["heldout"]==first["heldout"]
    for key in ("evaluation_forwards","prediction_forwards","online_prediction_forwards"):
        assert again[key]==first[key]
    assert validate_vbs_experiment(cfg.output_dir)["valid"]
