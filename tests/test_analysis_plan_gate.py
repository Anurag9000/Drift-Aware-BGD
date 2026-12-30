"""Confirmatory inference must have an unchanged complete plan and aggregate."""
import csv
import hashlib
import json
from dataclasses import dataclass

import pytest

from drift_aware_bgd.analysis_plan_gate import verify_confirmatory_aggregate
from drift_aware_bgd.paired_multitest import analyze_multitest_csv


@dataclass
class DummyJob:
    value: str
    def digest(self):
        return self.value + "z"*48


def _setup(tmp_path,monkeypatch):
    from drift_aware_bgd import experiments, suite_audit
    output=tmp_path/"aggregate"
    output.mkdir()
    plan=tmp_path/"plan.jsonl"
    plan.write_text("frozen two-method plan\n")
    jobs=[DummyJob("a"*16),DummyJob("b"*16)]
    monkeypatch.setattr(experiments,"read_plan",lambda _:jobs)
    audits=[]
    def fake_audit(*args,**kwargs):
        audits.append(kwargs)
        return {"complete":True,"total_jobs":2,
                "total_pairing_strata":1}
    monkeypatch.setattr(suite_audit,"audit_suite",fake_audit)
    rows=[
        {"job_id":"a"*16,"method":"none","seed":"41","R":"200",
         "evaluation_split":"test","training_seed":"41",
         "transformation_seed":"100041",
         "dataset_fingerprint_sha256":"c"*64,
         "prequential_nll":"1.2","final_mean_accuracy":"0.4"},
        {"job_id":"b"*16,"method":"proposal_selective","seed":"41","R":"200",
         "evaluation_split":"test","training_seed":"41",
         "transformation_seed":"100041",
         "dataset_fingerprint_sha256":"c"*64,
         "prequential_nll":"0.9","final_mean_accuracy":"0.5"},
    ]
    csv_file=output/"all_validated_runs.csv"
    def write_rows(items):
        with csv_file.open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(items)
    write_rows(rows)
    audit={
        "valid_jobs":2,"plan_jobs":2,"invalid_or_incomplete_jobs":[],
        "planned_manifest_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
        "aggregation_csv_sha256":hashlib.sha256(csv_file.read_bytes()).hexdigest(),
    }
    def write_audit():
        (output/"audit.json").write_text(json.dumps(audit))
    write_audit()
    return plan,csv_file,rows,audit,write_rows,write_audit,audits


def _verify(csv_file,plan):
    return verify_confirmatory_aggregate(
        csv_file,plan_path=plan,expected_total_jobs=2,
        expected_pairing_strata=1,
        required_methods=("none","proposal_selective"))


def test_complete_plan_and_csv_attestation_passes(tmp_path,monkeypatch):
    plan,csv_file,_,_,_,_,audits=_setup(tmp_path,monkeypatch)
    proof=_verify(csv_file,plan)
    assert proof["status"]=="complete_confirmatory_suite"
    assert proof["validated_csv_rows"]==2
    assert audits and audits[0]["check_results"] is True


def test_modified_csv_is_rejected_even_when_numbers_look_valid(tmp_path,monkeypatch):
    plan,csv_file,rows,_,write_rows,_,_=_setup(tmp_path,monkeypatch)
    rows[1]["prequential_nll"]="0.8"
    write_rows(rows)
    with pytest.raises(ValueError,match="checksum"):
        _verify(csv_file,plan)


def test_missing_plan_cell_refuses_inference(tmp_path,monkeypatch):
    plan,csv_file,rows,audit,write_rows,write_audit,_=_setup(tmp_path,monkeypatch)
    write_rows(rows[:1])
    audit["aggregation_csv_sha256"]=hashlib.sha256(csv_file.read_bytes()).hexdigest()
    audit["valid_jobs"]=1
    write_audit()
    with pytest.raises(ValueError,match="Incomplete"):
        _verify(csv_file,plan)


def test_false_complete_suite_audit_is_rejected(tmp_path,monkeypatch):
    plan,csv_file,_,_,_,_,_=_setup(tmp_path,monkeypatch)
    from drift_aware_bgd import suite_audit
    monkeypatch.setattr(suite_audit,"audit_suite",
                        lambda *_a,**_kw: {"complete":False})
    with pytest.raises(ValueError,match="not fully executed"):
        _verify(csv_file,plan)


def test_final_test_split_mandatory_for_confirmatory_use(tmp_path,monkeypatch):
    plan,csv_file,rows,audit,write_rows,write_audit,_=_setup(tmp_path,monkeypatch)
    rows[0]["evaluation_split"]="validation"
    write_rows(rows)
    audit["aggregation_csv_sha256"]=hashlib.sha256(csv_file.read_bytes()).hexdigest()
    write_audit()
    with pytest.raises(ValueError,match="held-out test"):
        _verify(csv_file,plan)


def test_csv_only_analysis_is_labeled_exploratory(tmp_path,monkeypatch):
    _,csv_file,_,_,_,_,_=_setup(tmp_path,monkeypatch)
    report=analyze_multitest_csv(
        str(csv_file),str(tmp_path/"inference.json"),
        treatment="proposal_selective",control="none",
        metrics=("prequential_nll",),bootstrap_samples=100)
    assert report["evidence_gate"]["status"]=="exploratory_csv_without_complete_plan"


def test_explicit_complete_plan_yields_verified_inference(tmp_path,monkeypatch):
    plan,csv_file,_,_,_,_,_=_setup(tmp_path,monkeypatch)
    result=analyze_multitest_csv(
        str(csv_file),str(tmp_path/"frozen_inference.json"),
        confirmatory_plan=str(plan),
        expected_total_jobs=2,expected_pairing_strata=1,
        required_methods=("none","proposal_selective"),
        treatment="proposal_selective",control="none",
        metrics=("prequential_nll",),bootstrap_samples=100)
    assert result["evidence_gate"]["full_artifact_audit_passed"]


def test_confirmatory_inference_never_allows_missing_pairs(tmp_path,monkeypatch):
    plan,csv_file,_,_,_,_,_=_setup(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="cannot allow incomplete"):
        analyze_multitest_csv(
            str(csv_file),str(tmp_path/"invalid.json"),
            confirmatory_plan=str(plan),
            expected_total_jobs=2,expected_pairing_strata=1,
            required_methods=("none","proposal_selective"),
            treatment="proposal_selective",control="none",
            metrics=("prequential_nll",),bootstrap_samples=100,
            allow_incomplete_pairs=True)


def test_single_contrast_confirmatory_report_names_omitted_methods(tmp_path,monkeypatch):
    plan,csv_file,_,_,_,_,_=_setup(tmp_path,monkeypatch)
    result=analyze_multitest_csv(
        str(csv_file),str(tmp_path/"single.json"),
        confirmatory_plan=str(plan),
        expected_total_jobs=2,expected_pairing_strata=1,
        required_methods=("none","proposal_selective","proposal_global"),
        treatment="proposal_selective",control="none",
        metrics=("prequential_nll",),bootstrap_samples=100)
    assert result["uncorrected_required_methods"]==["proposal_global"]
