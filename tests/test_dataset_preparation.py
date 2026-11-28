"""Dataset preparation is deduplicated, source-bound and precedes worker launch."""
from dataclasses import replace
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd import dataset_preparation as prep
from drift_aware_bgd import parallel_dispatch as dispatch


def _synthetic_plan(tmp_path):
    cfg=RunConfig()
    jobs=[]
    for seed in (901,902,903):
        stream=replace(cfg.stream,name="synthetic",scenario="stationary",
                       transition_steps=0,training_seed=seed,
                       transformation_seed=seed+10000,
                       total_steps=5,batch_size=4)
        jobs.append(replace(cfg,seed=seed,stream=stream,
                            output_dir=str(tmp_path/f"job_{seed}")))
    plan=tmp_path/"frozen_plan.jsonl"
    write_plan(jobs,plan)
    return plan,jobs


def test_identical_raw_prototypes_prepared_once_for_multiple_stream_seeds(
        tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"source_fingerprint",lambda:"a"*64)
    plan,_=_synthetic_plan(tmp_path)
    calls=[]
    original=prep.make_synthetic
    def counted(cfg):
        calls.append(cfg.training_seed)
        return original(cfg)
    monkeypatch.setattr(prep,"make_synthetic",counted)
    root=tmp_path/"data"
    manifest=tmp_path/"prepared.json"
    result=prep.prepare_plan_datasets(
        plan,data_root=root,output=manifest,download=False)
    assert result["complete"]
    assert result["plan_job_count"]==3
    assert result["prepared_group_count"]==1
    assert len(calls)==1
    record=result["prepared_groups"][0]
    assert record["train_examples"]==1000
    assert record["validation_examples"]==200
    assert record["test_examples"]==200
    assert record["planned_job_indices"]==[0,1,2]
    verified=prep.verify_dataset_preparation(
        plan,manifest,data_root=root)
    assert verified["valid"] and verified["planned_jobs"]==3
    assert verified["prepared_groups"]==1


def test_prepared_dataset_receipt_is_checked_before_parallel_dispatch(
        tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"source_fingerprint",lambda:"a"*64)
    monkeypatch.setattr(dispatch,"source_fingerprint",lambda:"a"*64)
    plan,_=_synthetic_plan(tmp_path)
    root=tmp_path/"data"
    receipt=tmp_path/"prepared.json"
    prep.prepare_plan_datasets(
        plan,data_root=root,output=receipt,download=False)
    preview=dispatch.run_parallel_dispatch(
        plan,device="cpu",data_root=str(root),dataset_receipt=receipt,
        output=tmp_path/"dry",dry_run=True)
    assert preview["dataset_preparation"]["planned_jobs"]==3
    assert preview["dataset_preparation"]["prepared_groups"]==1
    assert not (tmp_path/"dry").exists()


def test_stale_receipt_refuses_different_plan_or_data_root(tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"source_fingerprint",lambda:"a"*64)
    plan,jobs=_synthetic_plan(tmp_path)
    root=tmp_path/"data"
    receipt=tmp_path/"prepared.json"
    prep.prepare_plan_datasets(plan,data_root=root,output=receipt,
                               download=False)
    with pytest.raises(ValueError,match="stale or mismatched"):
        prep.verify_dataset_preparation(
            plan,receipt,data_root=tmp_path/"different")
    second=tmp_path/"changed_plan.jsonl"
    write_plan(jobs[:2],second)
    with pytest.raises(ValueError,match="stale or mismatched"):
        prep.verify_dataset_preparation(second,receipt,data_root=root)
    with pytest.raises(FileExistsError):
        prep.prepare_plan_datasets(
            plan,data_root=root,output=receipt,download=False)


def test_incomplete_or_duplicated_preparation_group_fails_closed(
        tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"source_fingerprint",lambda:"a"*64)
    plan,_=_synthetic_plan(tmp_path)
    root=tmp_path/"data"
    receipt=tmp_path/"prepared.json"
    prep.prepare_plan_datasets(plan,data_root=root,output=receipt,
                               download=False)
    document=json.loads(receipt.read_text())
    document["prepared_groups"][0]["planned_job_indices"]=[0,1,1]
    receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError,match="job coverage"):
        prep.verify_dataset_preparation(plan,receipt,data_root=root)


def test_raw_dataset_preparation_key_ignores_shift_schedule_not_split_seed():
    cfg=RunConfig().stream
    a=replace(cfg,name="permuted",transition_steps=50,
              scenario="balanced",severity="mild")
    b=replace(a,name="rotated",transition_steps=800,
              severity="strong",scenario="recurrence")
    c=replace(a,training_seed=cfg.training_seed+1)
    assert prep.dataset_preparation_key(a)==prep.dataset_preparation_key(b)
    assert prep.dataset_preparation_key(a)!=prep.dataset_preparation_key(c)


def test_prepared_validation_or_test_cardinality_cannot_be_forged(
        tmp_path,monkeypatch):
    monkeypatch.setattr(prep,"source_fingerprint",lambda:"a"*64)
    plan,_=_synthetic_plan(tmp_path)
    root=tmp_path/"data"
    receipt=tmp_path/"prepared_counts.json"
    prep.prepare_plan_datasets(plan,data_root=root,output=receipt,
                               download=False)
    original=json.loads(receipt.read_text())
    for name in ("validation_examples","test_examples"):
        forged=json.loads(json.dumps(original))
        forged["prepared_groups"][0][name]+=100
        receipt.write_text(json.dumps(forged))
        with pytest.raises(ValueError,match="split cardinality"):
            prep.verify_dataset_preparation(plan,receipt,data_root=root)
        receipt.write_text(json.dumps(original))


def test_raw_dataset_split_count_contracts():
    from drift_aware_bgd.config import StreamConfig
    assert prep.expected_dataset_split_counts(
        StreamConfig(name="synthetic"))=={
        "train":1000,"validation":200,"test":200}
    assert prep.expected_dataset_split_counts(
        StreamConfig(name="permuted",validation_size=5000))=={
        "train":55000,"validation":5000,"test":10000}
    assert prep.expected_dataset_split_counts(
        StreamConfig(name="cifar10",validation_size=5000))=={
        "train":45000,"validation":5000,"test":10000}
    assert prep.expected_dataset_split_counts(
        StreamConfig(name="gaussian",validation_size=500,
                     gaussian_train_size=7000,gaussian_test_size=1400))=={
        "train":7000,"validation":500,"test":1400}
