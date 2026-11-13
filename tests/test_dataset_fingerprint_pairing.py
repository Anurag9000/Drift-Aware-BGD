"""Dataset contents, not merely experiment labels, define a matched study."""
from drift_aware_bgd.analysis import paired_effects


def row(method,content_sha):
    return {
        "method":method,"evaluation_split":"validation",
        "code_fingerprint":"f"*64,"dataset_fingerprint_sha256":content_sha,
        "comparison_protocol_sha256":"a"*64,
        "adaptation_targets_sha256":"",
        "dataset":"synthetic","scenario":"balanced","ramp":"linear",
        "severity":"strong","R":"200","seed":"41","batch_size":"8",
        "total_steps":"20000","mc_samples":"10","prediction_samples":"10",
        "num_domains":"2","model_hidden":"200","training_seed":"41",
        "transformation_seed":"100041",
        "prequential_nll":"1.0" if method=="none" else "0.8",
    }


def test_dataset_content_mismatch_is_not_a_valid_pair():
    assert paired_effects([row("none","a"*64),row("selective","b"*64)],
                          bootstrap_samples=100)==[]


def test_matched_data_can_be_compared():
    result=paired_effects([row("none","a"*64),row("selective","a"*64)],
                          bootstrap_samples=100)
    assert len(result)==1
    assert result[0]["n_pairs"]==1
    assert result[0]["dataset_fingerprint_sha256"]=="a"*64
