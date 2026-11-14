"""Original dataset reuse is evaluator-only, exact and resumable."""
from copy import deepcopy

import pytest
import torch

from drift_aware_bgd.exposure_accounting import ExposureCounter
from drift_aware_bgd.exposure_validation import audit_exposure_trace


def _evidence():
    counter=ExposureCounter(dataset_size=5,num_domains=2)
    domains=[
        torch.tensor([0,0,1,1],dtype=torch.long),
        torch.tensor([-1,-1,0,1],dtype=torch.long),
    ]
    indices=[
        torch.tensor([1,1,2,2],dtype=torch.long),
        torch.tensor([1,3,1,2],dtype=torch.long),
    ]
    rows=[]
    for step,(d,i) in enumerate(zip(domains,indices),start=1):
        info=counter.observe(d,i)
        hist=[int((d==source).sum()) for source in range(2)]
        rows.append({
            "step":step,"source_domain_counts":hist,
            "continuous_transform_count":int((d==-1).sum()),**info})
    return counter,rows


def test_exact_unique_base_vs_domain_pair_reuse_and_conservation():
    counter,rows=_evidence()
    summary=counter.summary()
    assert summary["total_draws"]==8
    assert summary["unique_base_examples"]==3
    assert summary["repeated_base_example_draws"]==5
    assert summary["unique_domain_example_pairs"]==4
    assert summary["repeated_domain_example_draws"]==4
    assert set(summary["per_domain"])=={"-1","0","1"}
    audit=audit_exposure_trace(rows,summary,
        batch_size=4,dataset_size=5,num_domains=2)
    assert audit["valid"] and not audit["problems"]
    assert audit["reconstructed_unique_base"]==3
    assert audit["reconstructed_unique_domain_pairs"]==4


def test_checkpoint_roundtrip_preserves_all_reuse_state():
    source,rows=_evidence()
    save=source.state_dict()
    recovered=ExposureCounter(dataset_size=5,num_domains=2)
    recovered.load_state_dict(save)
    assert recovered.state_dict()==save
    d=torch.tensor([-1,0,1,-1],dtype=torch.long)
    i=torch.tensor([1,0,2,1],dtype=torch.long)
    assert source.observe(d,i)==recovered.observe(d,i)
    assert source.summary()==recovered.summary()


def test_checkpoint_refuses_inconsistent_counts_without_partial_update():
    original,_=_evidence()
    recovered=ExposureCounter(dataset_size=5,num_domains=2)
    saved=recovered.state_dict()
    invalid=deepcopy(original.state_dict())
    invalid["domain_draws"]["0"]+=1
    with pytest.raises(ValueError,match="Inconsistent"):
        recovered.load_state_dict(invalid)
    assert recovered.state_dict()==saved


@pytest.mark.parametrize("key,value",[
    ("cumulative_draws",7),("cumulative_unique_base_examples",4),
    ("new_unique_base_examples",10),("repeated_base_example_draws",0),
    ("new_unique_domain_example_pairs",-1),
])
def test_independent_auditor_detects_corrupt_step_arithmetic(key,value):
    counter,rows=_evidence()
    altered=deepcopy(rows)
    altered[1][key]=value
    report=audit_exposure_trace(altered,counter.summary(),
        batch_size=4,dataset_size=5,num_domains=2)
    assert not report["valid"]
    assert report["problems"]


def test_independent_auditor_detects_incorrect_source_counts():
    counter,rows=_evidence()
    altered=deepcopy(rows)
    altered[0]["source_domain_counts"]=[4,0]
    report=audit_exposure_trace(altered,counter.summary(),
        batch_size=4,dataset_size=5,num_domains=2)
    assert not report["valid"]
    assert any("Per-domain" in issue or "per-domain" in issue
               for issue in report["problems"])


def test_invalid_original_sample_index_never_mutates_state():
    counter=ExposureCounter(dataset_size=3,num_domains=2)
    before=counter.state_dict()
    with pytest.raises(ValueError,match="original sample index"):
        counter.observe(torch.tensor([0,1]),torch.tensor([1,3]))
    assert counter.state_dict()==before


def test_continuous_rotation_and_unvisited_domain_are_separate():
    counter=ExposureCounter(dataset_size=5,num_domains=3)
    env=counter.observe(torch.full((3,),-1,dtype=torch.long),
                        torch.tensor([0,1,2],dtype=torch.long))
    row={"step":1,"source_domain_counts":[0,0,0],
         "continuous_transform_count":3,**env}
    assert set(counter.summary()["per_domain"])=={"-1"}
    report=audit_exposure_trace([row],counter.summary(),
        batch_size=3,dataset_size=5,num_domains=3)
    assert report["valid"]


def test_learner_batch_stays_free_of_domain_or_example_ids():
    from drift_aware_bgd.data import LearnerBatch
    batch=LearnerBatch(torch.randn(2,3),torch.tensor([0,1]))
    assert set(vars(batch))=={"inputs","labels"}


def test_expected_dataset_pool_size_is_not_taken_from_untrusted_summary():
    from dataclasses import replace
    from drift_aware_bgd.config import StreamConfig
    from drift_aware_bgd.exposure_validation import expected_training_pool_size
    assert expected_training_pool_size(StreamConfig(name="synthetic"))==1000
    assert expected_training_pool_size(StreamConfig(name="gaussian"))==10000
    assert expected_training_pool_size(StreamConfig(
        name="permuted",validation_size=5000))==55000
    assert expected_training_pool_size(StreamConfig(
        name="continuous_rotation",validation_size=0))==60000
    assert expected_training_pool_size(StreamConfig(
        name="cifar10",validation_size=5000))==45000
    cfg=StreamConfig(name="synthetic")
    with pytest.raises(ValueError):
        expected_training_pool_size(replace(cfg,name="unknown"))


def test_self_reported_inflated_pool_size_is_rejected():
    counter,rows=_evidence()
    summary=counter.summary()
    forged=deepcopy(summary)
    forged["dataset_pool_size"]=10_000
    report=audit_exposure_trace(rows,forged,batch_size=4,
        dataset_size=5,num_domains=2)
    assert not report["valid"]
    assert any("dataset_pool_size" in x for x in report["problems"])
