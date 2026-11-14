"""Suite diagnostics must never select only the best performing runs."""
from dataclasses import replace
import json
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd import suite_diagnostics


def _plan(tmp_path):
    root=tmp_path/"root"
    root.mkdir()
    base=RunConfig()
    one=replace(base,output_dir="results/none")
    two=replace(base,output_dir="results/selective",
                diffusion=replace(base.diffusion,mode="selective"))
    plan=root/"planned.jsonl"
    write_plan([one,two],plan)
    return root,plan


def test_all_valid_runs_retained_including_low_performance_warnings(tmp_path,monkeypatch):
    root,plan=_plan(tmp_path)
    monkeypatch.setattr(suite_diagnostics,"audit_suite",
        lambda *a,**kw:{"complete":True,"matched_strata":1})
    def fake_diag(path,targets=None):
        return {"artifact_valid":True,
                "ready_for_scientific_aggregation":True,
                "flags":[{"category":"prequential_deterioration",
                          "severity":"warning"}],
                "all_predeclared_targets_met":False}
    monkeypatch.setattr(suite_diagnostics,"diagnose_run",fake_diag)
    result=suite_diagnostics.diagnose_suite(
        plan,"results/diagnostic_report.json",output_root=root,
        expected_jobs=2,expected_strata=1,
        required_methods=("none","selective"))
    assert result["evaluated_job_count"]==2
    assert len(result["results"])==2
    assert result["warning_counts"]["prequential_deterioration"]==2
    assert not any(x["all_predeclared_targets_met"] for x in result["results"])
    assert (root/"results/diagnostic_report.json").is_file()


def test_reject_unvalidated_matrix_before_writing_analysis(tmp_path,monkeypatch):
    root,plan=_plan(tmp_path)
    monkeypatch.setattr(suite_diagnostics,"audit_suite",
                        lambda *a,**kw:{"complete":False})
    with pytest.raises(ValueError,match="FULLY validated"):
        suite_diagnostics.diagnose_suite(
            plan,"results/diag.json",output_root=root,
            expected_jobs=2,expected_strata=1)
    assert not (root/"results/diag.json").exists()


def test_invalid_run_cannot_be_filtered_out_as_outlier(tmp_path,monkeypatch):
    root,plan=_plan(tmp_path)
    monkeypatch.setattr(suite_diagnostics,"audit_suite",
        lambda *a,**kw:{"complete":True,"matched_strata":1})
    def fake_diag(path,targets=None):
        if path.name=="selective":
            return {"artifact_valid":False,
                    "ready_for_scientific_aggregation":False,
                    "flags":[{"category":"artifact_invalid","severity":"error"}]}
        return {"artifact_valid":True,"ready_for_scientific_aggregation":True,
                "flags":[]}
    monkeypatch.setattr(suite_diagnostics,"diagnose_run",fake_diag)
    with pytest.raises(ValueError,match="integrity failure"):
        suite_diagnostics.diagnose_suite(
            plan,"results/diag.json",output_root=root,
            expected_jobs=2,expected_strata=1)
    assert not (root/"results/diag.json").exists()
