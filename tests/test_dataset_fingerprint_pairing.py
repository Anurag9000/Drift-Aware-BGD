"""Match exact data within a seed without splitting independent seed replicates."""
import pytest
from drift_aware_bgd.analysis import paired_effects, pareto_front


def row(method,content_sha,seed=41):
    return {
        "method":method,"evaluation_split":"validation",
        "code_fingerprint":"f"*64,"dataset_fingerprint_sha256":content_sha,
        "comparison_protocol_sha256":"a"*64,
        "adaptation_targets_sha256":"",
        "dataset":"synthetic","scenario":"balanced","ramp":"linear",
        "severity":"strong","R":"200","seed":str(seed),"batch_size":"8",
        "total_steps":"20000","mc_samples":"10","prediction_samples":"10",
        "num_domains":"2","model_hidden":"200","training_seed":str(seed),
        "transformation_seed":str(100000+seed),
        "prequential_nll":"1.0" if method=="none" else "0.8",
        "final_forgetting":"0.1","retention_auc":"0.8",
    }


def test_same_seed_dataset_content_mismatch_is_rejected():
    with pytest.raises(ValueError,match="dataset content"):
        paired_effects([row("none","a"*64),row("selective","b"*64)],
                       bootstrap_samples=100)
    with pytest.raises(ValueError,match="Different dataset contents"):
        pareto_front([row("none","a"*64),row("selective","b"*64)])


def test_same_seed_dataset_content_can_be_paired():
    result=paired_effects([row("none","a"*64),row("selective","a"*64)],
                          bootstrap_samples=100)
    assert len(result)==1 and result[0]["n_pairs"]==1


def test_distinct_seed_dataset_content_does_not_split_multi_seed_design():
    rows=[
        row("none","a"*64,41),row("selective","a"*64,41),
        row("none","b"*64,42),row("selective","b"*64,42),
    ]
    results=paired_effects(rows,bootstrap_samples=100)
    assert len(results)==1
    assert results[0]["n_pairs"]==2
    frontier=pareto_front(rows)
    assert len(frontier)==1
    assert frontier[0]["n_matched_seeds"]==2
