from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd.study_planner import plan_study
from drift_aware_bgd.suite_audit import audit_suite


def test_full_exploratory_study_plan_has_method_complete_strata(tmp_path):
    cfg=replace(RunConfig(),output_dir=str(tmp_path/"runs"))
    jobs=plan_study(cfg,study="transients",seeds=(901,902))
    plan=tmp_path/"all.jsonl"
    write_plan(jobs,plan)
    report=audit_suite(plan,required_methods=(
        "none","constant","uniform","selective"),check_results=False)
    assert report["complete"]
    assert report["total_jobs"]==32
    assert report["total_pairing_strata"]==8
    assert report["matched_strata"]==8


def test_missing_treatment_cannot_claim_complete_plan(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,),methods=("none","selective"))
    plan=tmp_path/"missing.jsonl"
    write_plan(jobs[1:],plan)
    result=audit_suite(plan,required_methods=("none","selective"),
                       check_results=False)
    assert not result["complete"]
    assert len(result["missing_pair_cells"])==1
    assert result["missing_pair_cells"][0]["missing_methods"]


def test_unexecuted_valid_plan_is_not_scientifically_complete(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,),methods=("none",))
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    result=audit_suite(plan,required_methods=("none",),check_results=True)
    assert not result["complete"]
    assert len(result["missing_results"])==4
    assert result["completed_valid_jobs"]==0


def test_required_methods_must_be_unique(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,),methods=("none",))
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    with pytest.raises(ValueError):
        audit_suite(plan,required_methods=("none","none"),check_results=False)


def test_declared_expected_grid_detects_missing_entire_factor(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,),methods=("none","selective"))
    # Removing BOTH methods from one factor fools merely per-existing-stratum
    # pairing checks; a frozen expected total/grid must still reject it.
    plan=tmp_path/"omitted_factor.jsonl"
    write_plan(jobs[2:],plan)
    result=audit_suite(plan,required_methods=("none","selective"),
        check_results=False,expected_total_jobs=8,expected_pairing_strata=4)
    assert result["count_mismatch"] and not result["complete"]
    assert not result["missing_pair_cells"]


def test_passive_detector_controls_are_paired_by_detector_not_diffusion(tmp_path):
    from drift_aware_bgd.bgd_control_plans import plan_bgd_controls
    jobs=plan_bgd_controls(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                          seeds=(901,902))
    plan=tmp_path/"controls.jsonl"
    write_plan(jobs,plan)
    audit=audit_suite(plan,method_dimension="detector",
                      required_methods=("bgd_plain","bgd_passive_ema"),
                      expected_total_jobs=4,expected_pairing_strata=2,
                      check_results=False)
    assert audit["complete"] and audit["matched_strata"]==2
    missing=tmp_path/"missing.jsonl"
    write_plan(jobs[:-1],missing)
    result=audit_suite(missing,method_dimension="detector",
                       required_methods=("bgd_plain","bgd_passive_ema"),
                       check_results=False)
    assert not result["complete"] and len(result["missing_pair_cells"])==1


def test_diffusion_comparisons_remain_default(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,))
    path=tmp_path/"study.jsonl"
    write_plan(jobs,path)
    audit=audit_suite(path,required_methods=(
        "none","constant","uniform","selective"),check_results=False)
    assert audit["complete"] and audit["method_dimension"]=="diffusion"
