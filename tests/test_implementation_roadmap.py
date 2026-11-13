"""Roadmap bookkeeping does not certify scientific execution."""
import json
from pathlib import Path


def test_all_181_requirements_are_present_and_ordered():
    root=Path(__file__).resolve().parents[1]
    doc=json.loads((root/"research"/"implementation_tasks.json").read_text())
    assert len(doc["phases"])==15
    assert [entry["id"] for entry in doc["tasks"]]==list(range(1,182))
    assert all(1<=t["phase"]<=15 and t["title"] for t in doc["tasks"])
    assert all(t["status"] in ("needs_audit","coded_unverified",
                               "full_checkout_verified",
                               "reference_parity_verified",
                               "hardware_verified","not_applicable")
               for t in doc["tasks"])


def test_no_implementation_claim_without_commit_reference():
    root=Path(__file__).resolve().parents[1]
    doc=json.loads((root/"research"/"implementation_tasks.json").read_text())
    for task in doc["tasks"]:
        if task["status"]!="needs_audit" and task["status"]!="not_applicable":
            assert len(task["commit"])==40
    assert not any(task["status"]=="hardware_verified" for task in doc["tasks"])
