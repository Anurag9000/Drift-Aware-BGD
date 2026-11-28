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


def test_detector_gate_requires_recall_in_each_drift_regime():
    obj = loaded("select_bc_detector.py")
    score = {"macro_recall": 2/3, "by_rate": [
        {"rate": 0, "recall": 1.0},
        {"rate": 200, "recall": 1.0},
        {"rate": 3200, "recall": 0.0},
    ]}
    assert not obj["meets_ratewise_recall"](score, 0.5)
    score["by_rate"][-1]["recall"] = 0.5
    assert obj["meets_ratewise_recall"](score, 0.5)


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
    assert len(plan["orchestration_file_sha256"]) == 9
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


def test_active_campaign_run_config_matches_frozen_detector_policy(tmp_path):
    obj = loaded("bc_rerun.py")
    root = tmp_path/"active"
    campaign = obj["Campaign"](root, "cpu")
    campaign.evidence.mkdir(parents=True)
    policy = {
        "warmup_steps": 2000, "cusum_fast_decay": .7,
        "cusum_instantaneous": False, "cusum_low": 1.0,
        "cusum_max": 100.0, "cusum_slow_decay": .98,
        "cusum_weights": [.5, .25, .25],
        "kl_evidence_basis": "total", "z_clip": 10,
    }
    (campaign.evidence/"rate_cusum.json").write_text(
        __import__("json").dumps({"signal_policy": policy}))
    calls = []
    campaign.call = lambda *args: calls.append(args)
    run = campaign.run("active_test", 9876, steps=2000, active=True,
                       method="proposal_selective", require_closed_loop=False)
    config = __import__("json").loads((campaign.cfgs/"active_test.json").read_text())
    assert config["detector"]["warmup_steps"] == 2000
    assert config["detector"]["cusum_weights"] == [.5, .25, .25]
    assert config["stream"]["batch_size"] == 512
    assert config["bgd"]["gradient_reduction"] == "sum"
    assert run.name == "active_test"
    assert len(calls) == 2
    assert "--cusum-calibration" in calls[0]


def test_primary_concurrency_uses_only_free_vram_and_available_ram():
    obj = loaded("run_bc_primary_parallel.py")
    choose = obj["choose_worker_count"]
    assert choose(12, 8595, 110000) == 4
    assert choose(1, 3584, 12288) == 1
    with __import__("pytest").raises(RuntimeError):
        choose(12, 3500, 110000)
    with __import__("pytest").raises(RuntimeError):
        choose(2, 20000, 9000)


def test_q_concurrency_uses_only_free_vram_and_available_ram():
    obj = loaded("run_bc_q_parallel.py")
    choose = obj["choose_worker_count"]
    assert choose(3, 8595, 110000) == 3
    assert choose(1, 3584, 12288) == 1
    with __import__("pytest").raises(RuntimeError):
        choose(3, 3500, 110000)
    with __import__("pytest").raises(RuntimeError):
        choose(3, 20000, 9000)
