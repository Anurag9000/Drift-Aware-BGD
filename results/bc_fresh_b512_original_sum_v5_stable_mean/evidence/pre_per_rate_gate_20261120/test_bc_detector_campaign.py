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


def test_gradual_transition_phase_is_not_split_by_proxy_zero_gaps():
    obj = loaded("select_bc_detector.py")
    env = [
        {"step": 1, "phase": "hold", "true_drift_rate_proxy": 0.0},
        {"step": 2, "phase": "transition", "true_drift_rate_proxy": 0.02},
        {"step": 3, "phase": "transition", "true_drift_rate_proxy": 0.0},
        {"step": 4, "phase": "transition", "true_drift_rate_proxy": 0.01},
        {"step": 5, "phase": "hold", "true_drift_rate_proxy": 0.0},
        {"step": 6, "phase": "transition", "true_drift_rate_proxy": 0.01},
        {"step": 7, "phase": "transition", "true_drift_rate_proxy": 0.0},
        {"step": 8, "phase": "hold", "true_drift_rate_proxy": 0.0},
    ]
    assert obj["first_shift_steps"](env) == [2, 6]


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
    assert plan["schema"] == "bc-fresh-b512-sum-v5-stable-mean"
    assert plan["bgd_hyperparameters"] == {
        "std_init": .015, "mean_eta": .1,
        "mean_update_scale_vs_reference": .025,
        "mc_samples": 10, "backend": "original"}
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
    assert cfg["bgd"]["std_init"] == .015
    assert cfg["bgd"]["mean_eta"] == .1
    assert cfg["detector"]["enabled"] is False
    assert cfg["detector"]["mode"] == "proposal_cusum"
    assert cfg["diffusion"]["mode"] == "none"


def test_status_reads_frozen_plan_after_code_fingerprint_changes(tmp_path, capsys):
    obj = loaded("bc_rerun.py")
    root = tmp_path/"fresh"
    campaign = obj["Campaign"](root, "cpu")
    campaign.freeze_plan()
    frozen = (root/"plan.json").read_text()
    campaign.fingerprint = "0"*64
    campaign.status()
    output = capsys.readouterr().out
    assert "plan source fingerprint matches current code: False" in output
    assert "pending   s_normalizer_9701" in output
    assert (root/"plan.json").read_text() == frozen
