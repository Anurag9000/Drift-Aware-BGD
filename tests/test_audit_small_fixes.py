"""Small robustness defects found by the full-source audit."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from drift_aware_bgd.config import BGDConfig, DetectorConfig, RunConfig
from drift_aware_bgd.detector import VolatilityDetector
from drift_aware_bgd.proposal_detector import ThreeSignalCUSUM


def test_update_recording_without_bgd_is_refused_at_validation():
    with pytest.raises(ValueError, match="undefined for FOO-VB"):
        replace(BGDConfig(), optimizer="foo_vb", track_b_record_updates=True).validate()


def test_original_backend_refuses_an_ignored_std_floor():
    with pytest.raises(ValueError, match="min_std"):
        replace(BGDConfig(), backend="original", min_std=1e-4).validate()


def test_point_checkpoint_does_not_alias_live_gradients():
    from drift_aware_bgd.point import PointOptimizer
    opt = PointOptimizer(torch.nn.Linear(2, 2), replace(BGDConfig(), optimizer="sgd", mc_samples=1))
    saved = opt.state_dict()["last_g"]
    name = next(iter(saved))
    opt.last_g[name].add_(1)
    assert not torch.equal(saved[name], opt.last_g[name])


@pytest.mark.parametrize("detector,field", [
    (VolatilityDetector, "history_grad"), (ThreeSignalCUSUM, "fast_grad")])
def test_detector_checkpoint_does_not_alias_live_state(detector, field):
    mode = "proposal_cusum" if detector is ThreeSignalCUSUM else "ema"
    live = detector(replace(DetectorConfig(), mode=mode, enabled=False))
    setattr(live, field, [torch.zeros(2)])
    saved = live.state_dict()
    getattr(live, field)[0].add_(1)
    assert torch.equal(saved[field][0], torch.zeros(2))


@pytest.mark.parametrize("change", [{"track_b_precision": "float64"},
                                    {"track_b_variant": "frozen_std"}])
def test_replay_builds_the_same_model_and_optimizer_as_training(change):
    from drift_aware_bgd.replay_main import _model_optimizer
    cfg = RunConfig()
    cfg = replace(cfg, bgd=replace(cfg.bgd, backend="original", **change),
                  model=replace(cfg.model, source_architecture="original",
                                initialization="legacy_xavier"))
    model, opt = _model_optimizer(cfg, torch.device("cpu"))
    if "track_b_precision" in change:
        assert next(model.parameters()).dtype == torch.float64
    else:
        assert type(opt).__name__ == "TrackBDiagnosticBGD"


def _tiny(tmp_path, **bgd):
    cfg = RunConfig()
    return replace(cfg,
        bgd=replace(cfg.bgd, mc_samples=1, prediction_samples=1, **bgd),
        stream=replace(cfg.stream, name="synthetic", num_domains=2, total_steps=6,
                       batch_size=4, transition_steps=2, validation_size=0,
                       max_eval_examples=20),
        detector=replace(cfg.detector, warmup_steps=2),
        output_dir=str(tmp_path/"run"), device="cpu",
        checkpoint_interval=3, evaluation_interval=3)


def test_resumed_successful_run_is_not_left_marked_failed(tmp_path):
    from drift_aware_bgd.training import train_run
    cfg = _tiny(tmp_path)
    train_run(cfg, stop_after=3)
    failure = tmp_path/"run"/"failure.json"
    failure.write_text('{"type": "RuntimeError"}')
    train_run(cfg, resume=True)
    assert not failure.exists()
    assert (tmp_path/"run"/"failure.resumed.json").exists()


def test_manifest_records_the_foo_solver_device(tmp_path, monkeypatch):
    import json
    from drift_aware_bgd.training import train_run
    monkeypatch.setenv("DRIFT_BGD_FOO_SOLVER_DEVICE", "cpu")
    train_run(_tiny(tmp_path, optimizer="foo_vb"), stop_after=1)
    manifest = json.loads((tmp_path/"run"/"manifest.json").read_text())
    assert manifest["foo_solver_device"] == "cpu"


def test_foo_vb_update_keeps_float64_precision(monkeypatch):
    from drift_aware_bgd import foo_vb_matrix
    seen = []
    real = foo_vb_matrix.solve_matrix_equation
    def spy(v, e, **kwargs):
        seen.append(kwargs.get("preserve_input_dtype"))
        return real(v, e, **kwargs)
    monkeypatch.setattr(foo_vb_matrix, "solve_matrix_equation", spy)
    from drift_aware_bgd.training import bgd_train_step
    model = torch.nn.Linear(3, 2).double()
    opt = foo_vb_matrix.MatrixFOOVB(model, mc_samples=1)
    bgd_train_step(model, opt, torch.ones(2, 3).double(), torch.tensor([0, 1]),
                   torch.Generator().manual_seed(0))
    assert seen and all(seen)


def test_download_command_prepares_the_configured_dataset(tmp_path, monkeypatch, capsys):
    import json
    from drift_aware_bgd import cli, replay_main
    seen = []
    def fake(cfg, root, download):
        seen.append(cfg.stream.name)
        return tuple((None, [0]*n) for n in (3, 2, 1))
    monkeypatch.setattr(replay_main, "_dataset", fake)
    def mnist_only(*args, **kwargs):
        raise AssertionError("download ignored the configured dataset")
    monkeypatch.setattr(cli, "load_mnist", mnist_only, raising=False)
    cfg = RunConfig()
    path = tmp_path/"cifar.json"
    cfg = replace(cfg, stream=replace(cfg.stream, name="cifar10"),
                  model=replace(cfg.model, input_dim=3072))
    cfg.save(path)
    cli.main(["download", "--config", str(path)])
    assert seen == ["cifar10"]
    assert json.loads(capsys.readouterr().out) == {"train": 3, "validation": 2, "test": 1}


def test_foo_resume_refuses_a_different_solver_device(tmp_path, monkeypatch):
    from drift_aware_bgd.training import train_run
    cfg = _tiny(tmp_path, optimizer="foo_vb")
    monkeypatch.delenv("DRIFT_BGD_FOO_SOLVER_DEVICE", raising=False)
    train_run(cfg, stop_after=3)
    monkeypatch.setenv("DRIFT_BGD_FOO_SOLVER_DEVICE", "cpu")
    with pytest.raises(ValueError, match="solver device"):
        train_run(cfg, resume=True)


def test_ci_installs_the_extras_that_the_suite_needs():
    """CI failed on every push: a test fits MixedLM but CI installed only [test]."""
    from pathlib import Path
    workflow = (Path(__file__).resolve().parents[1]/".github"/"workflows"/"ci.yml").read_text()
    assert 'pip install -e ".[test,stats,plot]"' in workflow


def test_documented_installs_include_the_extras_that_the_suite_needs():
    root = Path(__file__).resolve().parents[1]
    documents = [root / "README.md", *sorted((root / "docs").rglob("*.md"))]
    stale = [str(p.relative_to(root)) for p in documents if "[test,plot]" in p.read_text()]
    assert not stale, stale


def test_pipeline_doc_matches_calibration_restart_behaviour():
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/SOURCE_FIRST_PIPELINE.md").read_text()
    assert "--reuse-if-valid" in (root / "scripts/run_source_first_pipeline.sh").read_text()
    assert "--reuse-if-valid" in text


def test_readme_does_not_report_a_stale_ci_failure():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "Actions" not in text or ".github/workflows/ci.yml" in text
    assert "reports\nfailures" not in text and "reports immediate failures" not in text
    assert "Current\nGitHub Actions failures" not in text


def test_foo_vb_audit_does_not_deny_the_implemented_kl():
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/FOO_VB_REFERENCE_AUDIT.md").read_text()
    assert "`kl_from` explicitly returns None" not in text


def _doc(name):
    return " ".join((Path(__file__).resolve().parents[1] / name).read_text().split())


def test_budget_doc_example_satisfies_the_confirmatory_gate():
    text = _doc("docs/CONSTANT_PROCESS_NOISE_BUDGET.md")
    example = text.split("calibrate-proposal-constant \\")[1].split("To plan confirmatory")[0]
    assert example.count("--run-dir") >= 3
    assert "--min-steps 6000" in example


def test_pipeline_doc_names_all_budget_streams():
    assert "a separate 9702-seed validation stream" not in _doc("docs/SOURCE_FIRST_PIPELINE.md")


def test_docs_do_not_call_implemented_replay_future_work():
    assert "replay for the main BGD trainer remains future work" not in _doc("README.md")
    assert "a future independent replay command" not in _doc("docs/DATA_CONTENT_PROVENANCE.md")
    assert "replay and hardware integration remain future" not in _doc(
        "docs/TRACE_CHECKPOINT_RECOVERY.md")


def test_identity_doc_matches_trainer_use():
    assert "intentionally NOT yet used" not in _doc("docs/SCIENTIFIC_IDENTITIES.md")


def test_protocol_doc_matches_proposal_detector_and_required_audit():
    text = _doc("docs/SCIENTIFIC_PROTOCOL.md")
    assert "previous step's posterior KL" in text
    assert "remains an additional recommended stress test" not in text


def test_passive_alarm_budget_unit_is_minibatches():
    assert "alarms per 1,000 examples" not in _doc("docs/PASSIVE_ALARM_CALIBRATION.md")


def test_math_spec_cap_never_shrinks_the_posterior():
    assert "max(sigma_i^2, min(" in _doc("docs/MATHEMATICAL_SPECIFICATION.md")


def test_docs_state_the_foo_vb_kl_direction_that_the_code_computes():
    for name in ("docs/FOO_VB_REFERENCE_AUDIT.md", "docs/COMPLETION_LEDGER.md"):
        text = _doc(name)
        assert "KL(q_previous || q_updated)" not in text
        assert "q(previous)||q(updated)" not in text


def test_docs_have_no_escaped_backticks_and_close_every_code_fence():
    """An escaped backtick turns a code block into run-together text on GitHub."""
    root = Path(__file__).resolve().parents[1]
    broken = []
    for path in [root / "README.md", *sorted((root / "docs").rglob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        fences = sum(line.lstrip().startswith(("```", "~~~")) for line in text.splitlines())
        if "\\`" in text or fences % 2:
            broken.append(path.name)
    assert broken == []


def test_readme_names_bgd_correctly_and_says_when_schedules_are_frozen():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "BDG" not in readme
    paragraph = readme.split("- The source-first primary launcher", 1)[1].split("```", 1)[0]
    assert "PARALLEL_GPU_IDS" in paragraph


def test_pipeline_mode_table_lists_every_calibration_gate():
    text = (Path(__file__).resolve().parents[1] / "docs" / "SOURCE_FIRST_PIPELINE.md").read_text()
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| ")}
    assert "9720" in rows["calibrate"] and "9721" in rows["calibrate"]
    assert rows["calibrate"].index("9720") < rows["calibrate"].index("9702")
    for mode in ("pilot", "primary"):
        assert "all four frozen calibration and audit files" in rows[mode]
    for step in ("integrity verifiers", "requirement audit", "FOO-VB"):
        assert step in rows["verify"]


def test_math_spec_states_the_proposal_method_and_labels_the_exploratory_one():
    """The spec once labelled the exploratory diffusion law as the proposed method."""
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs" / "MATHEMATICAL_SPECIFICATION.md").read_text(encoding="utf-8")
    assert "Proposed process noise" not in text
    proposal = text.split("## Proposal VG-BGD process noise", 1)[1].split("\n## ", 1)[0]
    for piece in ("proposal_selective", "clip(r_i, g_min, 1)",
                  "min(q_max, strength * V * G_i)", "sigma_i^2 + Q_i"):
        assert piece in proposal
    cusum = text.split("## Proposal three-signal CUSUM", 1)[1].split("\n## ", 1)[0]
    for piece in ("1.4826", "leak * C_(t-1)", "(C_t - low) / (high - low)",
                  "V_t >= 0.5", "previous update", "warmup_steps"):
        assert piece in cusum
    config = (root / "src" / "drift_aware_bgd" / "config.py").read_text(encoding="utf-8")
    assert "cusum_high hysteresis" not in config


def test_pilot_run_config_uses_no_seed_reserved_for_another_role():
    # F-063: the pilot ran its model on the detector-normalizer calibration seed.
    import json
    from pathlib import Path

    from drift_aware_bgd.seed_splits import assert_reserved_seed_separation

    path = Path(__file__).resolve().parents[1] / "configs" / "proposal_balanced_run.json"
    config = json.loads(path.read_text())
    assert_reserved_seed_separation(
        config["seed"], config["stream"]["training_seed"], role="engineering")
