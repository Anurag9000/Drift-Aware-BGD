"""Research handoff bundles never describe absent training evidence as complete."""
import json

import pytest

from drift_aware_bgd import research_bundle


def test_draft_bundle_reports_every_missing_confirmation_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    inventory=research_bundle.research_bundle_inventory(
        tmp_path,strict=False)
    assert not inventory["strict_readiness"]
    assert inventory["planned_jobs"]==0
    assert any("plan" in x for x in inventory["blockers"])
    assert any("Research pipeline stages" in x
               for x in inventory["blockers"])


def test_strict_bundle_refuses_missing_evidence_before_mkdir(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    dest=tmp_path/"strict_bundle"
    with pytest.raises(ValueError,match="incomplete"):
        research_bundle.export_research_bundle(
            tmp_path,"results/plans/proposal.jsonl",dest)
    assert not dest.exists()


def test_draft_output_is_explicitly_labeled_and_create_only(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    dest=tmp_path/"draft_bundle"
    result=research_bundle.export_research_bundle(
        tmp_path,"results/plans/proposal.jsonl",dest,draft=True)
    assert result["draft"] is True
    assert not result["strict_readiness"]
    evidence=json.loads((dest/"evidence.json").read_text())
    assert evidence["blockers"]
    assert evidence["source_fingerprint"]=="a"*64
    assert "DRAFT" in (dest/"README.md").read_text()
    with pytest.raises(FileExistsError):
        research_bundle.export_research_bundle(
            tmp_path,"results/plans/proposal.jsonl",dest,draft=True)



def test_draft_contains_verified_completion_stamp(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    dest=tmp_path/"research_archive"
    research_bundle.export_research_bundle(
        tmp_path,"results/plans/proposal.jsonl",dest,draft=True)
    report=research_bundle.validate_research_bundle(dest)
    assert report["status"]=="verified_local_bundle_contents"
    assert report["draft"] and not report["strict_readiness"]
    assert (dest/"COMPLETE.json").is_file()
    (dest/"README.md").write_text("tampered")
    with pytest.raises(ValueError,match="modified"):
        research_bundle.validate_research_bundle(dest)


def test_unsafe_symlinked_calibration_is_never_inventoried(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    sensitive=tmp_path.parent/"private_source.txt"
    sensitive.write_text("must never be archived\n")
    target=tmp_path/"results/calibration/proposal_cusum.json"
    target.parent.mkdir(parents=True)
    target.symlink_to(sensitive)
    inventory=research_bundle.research_bundle_inventory(tmp_path,strict=False)
    assert any("unsafe" in x.lower() or "symlink" in x.lower()
               for x in inventory["blockers"])
    assert not any(x["path"]=="results/calibration/proposal_cusum.json"
                   for x in inventory["evidence"])


def test_export_rolls_back_if_artifact_copy_fails(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    calibration=tmp_path/"results/calibration/proposal_cusum.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text('{"threshold": 1}\n')
    destination=tmp_path/"bundle"
    def failed_copy(*args,**kwargs):
        raise OSError("injected storage failure")
    monkeypatch.setattr(research_bundle.shutil,"copy2",failed_copy)
    with pytest.raises(OSError,match="storage failure"):
        research_bundle.export_research_bundle(
            tmp_path,"results/plans/proposal.jsonl",destination,draft=True)
    assert not destination.exists()
    assert not list(tmp_path.glob(".research_bundle_pending_*"))


def test_copy_is_reverified_against_original_sha(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    calibration=tmp_path/"results/calibration/proposal_cusum.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text('{"threshold": 1}\n')
    destination=tmp_path/"bundle"
    original=research_bundle.shutil.copy2
    def mutate_original(src,dst,*args,**kwargs):
        result=original(src,dst,*args,**kwargs)
        calibration.write_text('{"threshold": 2}\n')
        return result
    monkeypatch.setattr(research_bundle.shutil,"copy2",mutate_original)
    with pytest.raises(ValueError,match="changed during export"):
        research_bundle.export_research_bundle(
            tmp_path,"results/plans/proposal.jsonl",destination,draft=True)
    assert not destination.exists()


def test_bundle_verifier_rejects_tampered_copied_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    calibration=tmp_path/"results/calibration/proposal_cusum.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text('{"threshold": 1}\n')
    destination=tmp_path/"bundle"
    research_bundle.export_research_bundle(
        tmp_path,"results/plans/proposal.jsonl",destination,draft=True)
    assert research_bundle.validate_research_bundle(destination)["verified_copied_artifacts"]==1
    copied=destination/"artifacts/results/calibration/proposal_cusum.json"
    copied.write_text('{"threshold": 99}\n')
    with pytest.raises(ValueError,match="hash mismatch"):
        research_bundle.validate_research_bundle(destination)


def test_bad_plan_is_blocker_in_draft_not_hidden_from_scientific_record(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    plan=tmp_path/"results/plans/proposal.jsonl"
    plan.parent.mkdir(parents=True)
    plan.write_text("not json\n")
    inventory=research_bundle.research_bundle_inventory(tmp_path,strict=False)
    assert not inventory["strict_readiness"]
    assert any("Invalid frozen confirmatory plan" in reason
               for reason in inventory["blockers"])



def test_published_bundle_does_not_accept_unlisted_artifacts(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    calibration=tmp_path/"results/calibration/proposal_cusum.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text('{"threshold": 1}\n')
    destination=tmp_path/"bundle"
    research_bundle.export_research_bundle(
        tmp_path,"results/plans/proposal.jsonl",destination,draft=True)
    extra=destination/"artifacts/results/calibration/undeclared.txt"
    extra.write_text("unapproved contents")
    with pytest.raises(ValueError,match="missing or undeclared"):
        research_bundle.validate_research_bundle(destination)
    extra.unlink()
    assert research_bundle.validate_research_bundle(destination)["verified_copied_artifacts"]==1


def test_bundle_verifier_rejects_symlinked_copied_artifact(tmp_path,monkeypatch):
    monkeypatch.setattr(research_bundle,"source_fingerprint",lambda:"a"*64)
    calibration=tmp_path/"results/calibration/proposal_cusum.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text('{"threshold": 1}\n')
    destination=tmp_path/"bundle"
    research_bundle.export_research_bundle(
        tmp_path,"results/plans/proposal.jsonl",destination,draft=True)
    copied=destination/"artifacts/results/calibration/proposal_cusum.json"
    copied.unlink()
    copied.symlink_to(calibration)
    with pytest.raises(ValueError,match="Symlink"):
        research_bundle.validate_research_bundle(destination)
