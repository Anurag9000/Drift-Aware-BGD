"""Paired inference and aggregation cannot combine different frozen target definitions."""
from drift_aware_bgd.analysis import paired_effects, rate_interactions


def row(method, ref_hash, rate=200):
    return {
        "method":method, "evaluation_split":"validation",
        "adaptation_targets_sha256":ref_hash,
        "code_fingerprint":"a"*64,
        "dataset":"synthetic","scenario":"balanced","ramp":"linear",
        "severity":"strong","R":str(rate),"seed":"41",
        "batch_size":"8","mc_samples":"1","prediction_samples":"1",
        "num_domains":"2","model_hidden":"200",
        "training_seed":"41","transformation_seed":"100041",
        "prequential_nll":"1.2" if method=="none" else "0.8",
    }


def test_different_adaptation_targets_prevent_cross_method_pairing():
    rows=[row("none","b"*64),row("selective","c"*64)]
    assert paired_effects(rows,bootstrap_samples=100)==[]


def test_same_frozen_targets_allow_pairing():
    rows=[row("none","b"*64),row("selective","b"*64)]
    matched=paired_effects(rows,bootstrap_samples=100)
    assert len(matched)==1
    assert matched[0]["n_pairs"]==1
    assert matched[0]["adaptation_targets_sha256"]=="b"*64


def test_rate_effects_cannot_mix_target_revisions():
    rows=[row("none","b"*64,0),row("selective","b"*64,0),
          row("none","b"*64,200),row("selective","c"*64,200)]
    assert rate_interactions(rows,bootstrap_samples=100)==[]
