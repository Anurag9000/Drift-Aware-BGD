"""All predeclared treatments belong to one family, not three cherry-picked families."""
from copy import deepcopy
import pytest

from drift_aware_bgd.paired_multitest import (
    paired_multitreatment_inference,paired_multitest_inference,
    analyze_multitest_csv,
)


METHODS=("none","proposal_constant","proposal_global","proposal_selective")
TREATMENTS=METHODS[1:]


def _rows(seeds=(41,42,43,44,45),rates=(0,50,200,800,3200),
          severities=("mild","medium","strong")):
    values={"none":1.0,"proposal_constant":.95,
            "proposal_global":.9,"proposal_selective":.8}
    out=[]
    for severity in severities:
        for rate in rates:
            for seed in seeds:
                for method in METHODS:
                    val=values[method]
                    out.append({
                        "R":str(rate),"severity":severity,"method":method,
                        "seed":str(seed),"training_seed":str(seed),
                        "transformation_seed":str(100000+seed),
                        "dataset_fingerprint_sha256":str(seed)*64,
                        "evaluation_split":"test",
                        "prequential_nll":str(val),
                        "final_mean_accuracy":str(1-val/3),
                    })
    return out


def test_three_treatments_have_ninety_hypotheses_not_thirty():
    rows=_rows()
    assert len(rows)==300
    report=paired_multitreatment_inference(
        rows,control="none",treatments=TREATMENTS,
        bootstrap_samples=100)
    assert report["hypothesis_family_size"]==90
    assert len(report["comparisons"])==90
    resolution=report["signflip_resolution_audit"]
    assert not resolution["any_contrast_first_holm_rejection_feasible"]
    assert resolution["minimum_paired_seeds_for_first_holm_005"]==12
    assert {row["treatment"] for row in report["comparisons"]}==set(TREATMENTS)
    assert all(row["paired_seed_count"]==5 for row in report["comparisons"])


def test_joint_family_correction_is_not_separately_adjusted_per_treatment():
    rows=_rows(seeds=tuple(range(41,49)),rates=(200,),severities=("strong",))
    single=paired_multitest_inference(
        rows,control="none",treatment="proposal_selective",
        metrics=("prequential_nll",),bootstrap_samples=100)
    combined=paired_multitreatment_inference(
        rows,control="none",treatments=TREATMENTS,
        metrics=("prequential_nll",),bootstrap_samples=100)
    assert combined["hypothesis_family_size"]==3
    selected=next(row for row in combined["comparisons"]
                  if row["treatment"]=="proposal_selective")
    original=single["comparisons"][0]
    assert selected["signflip_p_value"]==original["signflip_p_value"]
    assert selected["holm_adjusted_p"]>=original["holm_adjusted_p"]
    assert selected["holm_adjusted_p"]>original["holm_adjusted_p"]


def test_missing_one_treatment_seed_fails_closed():
    rows=_rows(seeds=(41,42),rates=(200,),severities=("strong",))
    rows=[r for r in rows if not (
        r["method"]=="proposal_global" and r["seed"]=="42")]
    with pytest.raises(ValueError,match="incomplete paired"):
        paired_multitreatment_inference(
            rows,control="none",treatments=TREATMENTS,
            metrics=("prequential_nll",),bootstrap_samples=100)


def test_duplicate_control_or_treatment_rejected():
    rows=_rows(seeds=(41,42),rates=(200,),severities=("strong",))
    for treatments in ((),("none",),("proposal_selective","proposal_selective")):
        with pytest.raises(ValueError,match="Treatments"):
            paired_multitreatment_inference(
                rows,control="none",treatments=treatments,
                metrics=("prequential_nll",),bootstrap_samples=100)


def test_confirmatory_multi_family_must_match_declared_methods(tmp_path):
    output=tmp_path/"not_written.json"
    with pytest.raises(ValueError,match="must include every"):
        analyze_multitest_csv(
            str(tmp_path/"missing.csv"),str(output),
            confirmatory_plan=str(tmp_path/"plan.jsonl"),
            expected_total_jobs=300,expected_pairing_strata=75,
            required_methods=METHODS,
            treatments=("proposal_selective",),
            control="none",
            metrics=("prequential_nll",),bootstrap_samples=100)
