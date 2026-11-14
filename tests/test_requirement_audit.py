"""Regression checks for exact 181-item source/test coverage without false completion."""
from copy import deepcopy
import json

import pytest

from drift_aware_bgd.requirement_audit import (
    audit_requirement_coverage,export_requirement_coverage,
)


def _fixture(tmp_path):
    for filename in (
        "src/drift_aware_bgd/contract.py",
        "tests/test_contract.py",
        "docs/contract.md",
    ):
        file=tmp_path/filename
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text("verified as existing path only\n")
    tracker={
        "tasks":[{"id":n,"phase":1 if n<=6 else 2,
                  "title":f"Requirement {n}","status":"needs_audit"}
                 for n in range(1,182)]
    }
    trace={
        "tasks":[{"id":n,"phase":1 if n<=6 else 2,
                  "title":f"Requirement {n}","tracker_status":"needs_audit",
                  "source_commit":None,
                  "source_files":[],"test_files":[],"documentation_files":[]}
                 for n in range(1,182)]
    }
    (tmp_path/"research").mkdir()
    return tracker,trace


def _write(tmp_path,tracker,trace):
    (tmp_path/"research/implementation_tasks.json").write_text(
        json.dumps(tracker))
    (tmp_path/"research/requirement_traceability.json").write_text(
        json.dumps(trace))


def test_structural_audit_is_honest_about_unimplemented_tasks(tmp_path):
    road,trace=_fixture(tmp_path)
    first=trace["tasks"][0]
    first["source_files"]=["src/drift_aware_bgd/contract.py"]
    first["test_files"]=["tests/test_contract.py"]
    first["documentation_files"]=["docs/contract.md"]
    _write(tmp_path,road,trace)
    result=audit_requirement_coverage(tmp_path)
    assert result["structurally_valid"]
    assert not result["all_requirement_coverage_complete"]
    assert result["roadmap_task_count"]==181
    assert result["mapped_source_requirements"]==1
    assert result["mapped_test_requirements"]==1
    assert result["mapped_documentation_requirements"]==1
    assert result["mapped_both_source_and_test"]==1
    assert result["mapping_gap_count"]==180
    assert result["test_execution_verified"] is False


def test_status_or_commit_mismatch_rejected(tmp_path):
    road,trace=_fixture(tmp_path)
    road["tasks"][0].update(status="coded_unverified",
                            commit="a"*40)
    trace["tasks"][0]["tracker_status"]="coded_unverified"
    trace["tasks"][0]["source_commit"]="b"*40
    _write(tmp_path,road,trace)
    result=audit_requirement_coverage(tmp_path)
    assert not result["structurally_valid"]
    assert any("status/source commit" in text
               for text in result["structural_problems"])


def test_unsafe_or_missing_paths_fail_source_evidence(tmp_path):
    road,trace=_fixture(tmp_path)
    trace["tasks"][0]["source_files"]=[
        "src/drift_aware_bgd/../../unexpected.py"]
    trace["tasks"][0]["test_files"]=["tests/missing.py"]
    _write(tmp_path,road,trace)
    report=audit_requirement_coverage(tmp_path)
    assert not report["structurally_valid"]
    assert report["missing_path_count"]>=1
    assert any("unsafe" in issue for issue in report["structural_problems"])


def test_duplicate_or_missing_requirement_ids_fail_closed(tmp_path):
    road,trace=_fixture(tmp_path)
    road["tasks"][0]["id"]=2
    _write(tmp_path,road,trace)
    report=audit_requirement_coverage(tmp_path)
    assert not report["structurally_valid"]
    assert any("duplicated" in text or "exactly 1 through 181" in text
               for text in report["structural_problems"])


def test_report_is_create_only_even_when_coverage_is_incomplete(tmp_path):
    road,trace=_fixture(tmp_path)
    _write(tmp_path,road,trace)
    path=tmp_path/"reports/coverage.json"
    report=export_requirement_coverage(tmp_path,path,strict=False)
    assert not report["all_requirement_coverage_complete"]
    assert json.loads(path.read_text())==report
    with pytest.raises(FileExistsError):
        export_requirement_coverage(tmp_path,path,strict=False)
    reused=export_requirement_coverage(
        tmp_path,path,strict=False,reuse_if_valid=True)
    assert reused==report
    changed=json.loads(path.read_text())
    changed["mapped_source_requirements"]=999
    path.write_text(json.dumps(changed))
    with pytest.raises(FileExistsError,match="stale or changed"):
        export_requirement_coverage(
            tmp_path,path,strict=False,reuse_if_valid=True)


def test_strict_mode_refuses_to_call_unverified_tasks_completed(tmp_path):
    road,trace=_fixture(tmp_path)
    _write(tmp_path,road,trace)
    with pytest.raises(ValueError,match="Unresolved"):
        export_requirement_coverage(tmp_path,tmp_path/"strict.json",
                                    strict=True)
    assert (tmp_path/"strict.json").exists()


def test_all_coded_requirements_need_real_source_commit(tmp_path):
    road,trace=_fixture(tmp_path)
    road["tasks"][0]["status"]="coded_unverified"
    trace["tasks"][0]["tracker_status"]="coded_unverified"
    _write(tmp_path,road,trace)
    report=audit_requirement_coverage(tmp_path)
    assert not report["structurally_valid"]
    assert any("40-hex" in text
               for text in report["structural_problems"])
