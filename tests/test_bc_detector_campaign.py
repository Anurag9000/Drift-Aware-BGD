"""Fail-closed B/C detector and campaign structural regression tests."""
from __future__ import annotations
from pathlib import Path
import runpy

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def loaded(name):
    return runpy.run_path(str(SCRIPTS/name), run_name="__bc_import__")


def test_onset_detection_does_not_look_at_labels_or_task_identifiers():
    obj = loaded("select_bc_detector.py")
    env = [
        {"step": 1, "true_drift_rate_proxy": 0.0},
        {"step": 2, "true_drift_rate_proxy": 0.02},
        {"step": 3, "true_drift_rate_proxy": 0.02},
        {"step": 4, "true_drift_rate_proxy": 0.0},
        {"step": 5, "true_drift_rate_proxy": 0.01},
        {"step": 6, "true_drift_rate_proxy": 0.0},
    ]
    assert obj["first_shift_steps"](env) == [2, 5]
    result = obj["detection_score"]([3, 6, 8], [2, 5], 2)
    assert result["true_changes"] == 2
    assert result["matched_changes"] == 2
    assert result["unmatched_alarms"] == 1
    assert result["mean_delay"] == 1


def test_large_delay_is_not_counted_as_success():
    obj = loaded("select_bc_detector.py")
    result = obj["detection_score"]([11], [2], 3)
    assert result["recall"] == 0
    assert result["unmatched_alarms"] == 1


def test_fresh_campaign_plan_contains_disjoint_protocol_stages(tmp_path):
    obj = loaded("bc_rerun.py")
    root = tmp_path/"fresh"
    camp = obj["Campaign"](root, "cpu")
    records = camp.freeze_plan()
    assert len(records) == 38
    ids = [j["name"] for j in records]
    assert len(set(ids)) == len(ids)
    primary = [j for j in records if j["kind"] == "primary"]
    assert len(primary) == 12
    assert {(j["rate"], j["method"]) for j in primary} == {
        (r, m) for r in (0, 200, 3200)
        for m in ("none","proposal_constant","proposal_global","proposal_selective")
    }
    frozen = (root/"plan.json").read_text()
    assert "gradient_reduction" in frozen
    assert len(camp.fingerprint) == 64
    import json
    plan = json.loads((root/"plan.json").read_text())
    assert len(plan["orchestration_file_sha256"]) == 6
    assert all(len(digest) == 64 for digest in plan["orchestration_file_sha256"].values())
    # Planning cannot cause training, and must be idempotent.
    assert camp.freeze_plan() == records
    assert (root/"plan.json").read_text() == frozen


def test_fresh_run_configs_enforce_sum_gradient_and_b512(tmp_path):
    obj = loaded("bc_rerun.py")
    campaign = obj["Campaign"](tmp_path/"r", "cpu")
    cfg = campaign.build("test_passive", 9800, rate=3200)
    assert cfg["stream"]["batch_size"] == 512
    assert cfg["stream"]["transition_steps"] == 3200
    assert cfg["bgd"]["gradient_reduction"] == "sum"
    assert cfg["detector"]["enabled"] is False
    assert cfg["detector"]["mode"] == "proposal_cusum"
    assert cfg["diffusion"]["mode"] == "none"


def test_frozen_selection_is_reused_only_for_the_same_source(tmp_path):
    import json
    import pytest
    frozen = loaded("bc_rerun.py")["selection_is_frozen"]
    assert not frozen(tmp_path, "a"*64)
    (tmp_path/"drift_audit.json").write_text(json.dumps({"source_fingerprint": "a"*64}))
    (tmp_path/"rate_cusum.json").write_text("{}")
    assert frozen(tmp_path, "a"*64)
    with pytest.raises(RuntimeError, match="another source"):
        frozen(tmp_path, "b"*64)


def test_campaign_proofs_without_a_source_fingerprint_are_refused(tmp_path):
    import json
    import pytest
    obj = loaded("bc_rerun.py")
    camp = obj["Campaign"](tmp_path/"campaign", "cpu")
    camp.evidence.mkdir(parents=True)
    bound = {"code_fingerprint": camp.fingerprint, "passed": True}
    for name in ("rate_cusum.json", "stationary_audit.json", "closed_loop.json"):
        (camp.evidence/name).write_text(json.dumps(bound))
    (camp.evidence/"drift_audit.json").write_text(json.dumps(
        {"independent_audit": {"macro_recall": 1.0}}))
    with pytest.raises(RuntimeError, match="Wrong code revision"):
        camp._require_proofs()
    (camp.evidence/"drift_audit.json").write_text(json.dumps(
        {"source_fingerprint": camp.fingerprint,
         "independent_audit": {"macro_recall": 1.0}}))
    camp._require_proofs()
