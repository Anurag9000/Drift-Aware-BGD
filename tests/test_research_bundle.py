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
