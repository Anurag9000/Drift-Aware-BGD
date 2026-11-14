from copy import deepcopy
import math
import pytest

from drift_aware_bgd.paired_multitest import (
    exact_or_mc_signflip, adjusted_pvalues, paired_multitest_inference,
)


def _rows(n=5):
    output=[]
    for seed in range(100,100+n):
        for method,loss in (("none",1.0),("proposal_selective",.8)):
            output.append({
                "R":"200", "seed":str(seed),"method":method,
                "evaluation_split":"test",
                "training_seed":str(seed),"transformation_seed":str(seed+10000),
                "dataset_fingerprint_sha256":"a"*64,
                "prequential_nll":str(loss),
                "final_mean_accuracy":str(.7 if method=="none" else .8),
            })
    return output


def test_exact_two_sided_sign_flip_for_five_consistent_seed_effects():
    outcome=exact_or_mc_signflip([1.,1.,1.,1.,1.])
    # With five seeds the minimum exact 2-sided p is 2/32=0.0625.
    assert outcome["exact"]
    assert outcome["permutations"]==32
    assert outcome["p_value"]==pytest.approx(.0625)


def test_exact_vs_mc_mode_is_deterministically_reproducible():
    diff=[.1]*20
    first=exact_or_mc_signflip(diff,iterations=1000,seed=43)
    second=exact_or_mc_signflip(diff,iterations=1000,seed=43)
    assert first==second
    assert not first["exact"] and first["p_value"]>0


def test_known_bh_and_holm_adjustments():
    values=[.01,.04,.03]
    assert adjusted_pvalues(values,method="bh")==pytest.approx([.03,.04,.04])
    assert adjusted_pvalues(values,method="holm")==pytest.approx([.03,.06,.06])
    with pytest.raises(ValueError):
        adjusted_pvalues([float("nan")],method="bh")


def test_paired_multimetric_correction_and_seed_tracking():
    result=paired_multitest_inference(
        _rows(),metrics=("prequential_nll","final_mean_accuracy"),
        bootstrap_samples=200)
    assert result["hypothesis_family_size"]==2
    assert not result["missing_pairs"]
    for comparison in result["comparisons"]:
        assert comparison["paired_seed_count"]==5
        assert comparison["signflip_p_value"]==pytest.approx(.0625)
        assert comparison["holm_adjusted_p"] >= comparison["signflip_p_value"]
        assert comparison["bh_adjusted_q"] >= comparison["signflip_p_value"]
        assert comparison["bootstrap_95_lower"] <= comparison["bootstrap_95_upper"]
    loss=next(x for x in result["comparisons"]
              if x["metric"]=="prequential_nll")
    assert loss["effect_treatment_minus_control"]==pytest.approx(-.2)


def test_missing_method_pair_and_inconsistent_source_rejected():
    rows=_rows()
    rows.pop()
    with pytest.raises(ValueError,match="incomplete paired"):
        paired_multitest_inference(rows,metrics=("prequential_nll",))
    rows=_rows()
    rows[1]["dataset_fingerprint_sha256"]="b"*64
    with pytest.raises(ValueError,match="different"):
        paired_multitest_inference(rows,metrics=("prequential_nll",))


def test_mixed_evaluation_splits_are_not_pooled():
    rows=_rows(3)
    rows.extend([dict(x,evaluation_split="validation") for x in _rows(3)])
    result=paired_multitest_inference(
        rows,metrics=("prequential_nll",),bootstrap_samples=200)
    assert result["hypothesis_family_size"]==2


def test_duplicate_methods_fail_closed():
    rows=_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError,match="Duplicate"):
        paired_multitest_inference(rows,metrics=("prequential_nll",))


def test_missing_source_or_split_identity_fails_closed():
    missing_source=_rows()
    missing_source[1].pop("training_seed")
    with pytest.raises(ValueError,match="provenance"):
        paired_multitest_inference(missing_source,metrics=("prequential_nll",))
    missing_split=_rows()
    missing_split[0].pop("evaluation_split")
    with pytest.raises(ValueError,match="evaluation split"):
        paired_multitest_inference(missing_split,metrics=("prequential_nll",))
