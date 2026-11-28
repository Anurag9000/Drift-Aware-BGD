"""Source-first configuration can execute its calibration stages without oracle labels."""
from pathlib import Path
import json
from drift_aware_bgd.config import RunConfig


def test_stationary_calibration_config_uses_independent_seed():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_stationary_calibration.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9701
    assert cfg.diffusion.mode == "none"
    assert cfg.detector.mode == "proposal_cusum"
    assert not cfg.detector.enabled
    assert cfg.bgd.backend == "original"
    assert cfg.model.source_architecture == "original"


def test_budget_calibration_source_is_distinct_and_valid():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9702
    assert cfg.seed not in {41,42,43,44,45,901,9701}
    assert cfg.stream.scenario == "balanced"
    # Staging config must parse before --cusum-calibration is supplied.
    assert cfg.diffusion.mode == "none"
    assert not cfg.detector.enabled
    assert cfg.bgd.backend == "original"
    assert cfg.model.source_architecture == "original"
    assert cfg.stream.total_steps == 2000


def test_historical_reference_is_a_distinct_2019_protocol():
    p = Path(__file__).resolve().parents[1]/"configs"/"original_paper_continuous_10domain.json"
    cfg = RunConfig.load(p)
    assert cfg.stream.scenario == "paper_profile"
    assert cfg.stream.total_steps == 200*469
    assert cfg.stream.num_domains == 10
    assert cfg.stream.validation_size == 0
    assert cfg.seed == cfg.stream.transformation_seed == 2019


def test_independent_stationary_threshold_holdout_config():
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_stationary_threshold.json"
    cfg = RunConfig.load(p)
    assert cfg.seed == cfg.stream.training_seed == 9703
    assert cfg.seed not in {41,42,43,44,45,901,9701,9702}
    assert cfg.stream.scenario == "stationary"
    assert cfg.detector.mode == "proposal_cusum" and not cfg.detector.enabled
    assert cfg.bgd.backend == "original"


def test_budget_staging_config_is_valid_before_cusum_cli_override():
    """Regression: parsing --config must not reject a disabled detector."""
    from dataclasses import replace
    p = Path(__file__).resolve().parents[1]/"configs"/"proposal_budget_validation.json"
    cfg = RunConfig.load(p)
    assert cfg.detector.mode == "ema" and not cfg.detector.enabled
    # CLI replaces BOTH method and detector with independently calibrated values.
    calibrated = replace(cfg, detector=replace(cfg.detector,
            mode="proposal_cusum", enabled=True,
            calibration={k: {"median":0.0,"mad":1.0,"scale_floor":0.01}
                         for k in ("surprise","kl","conflict")}),
            diffusion=replace(cfg.diffusion, mode="proposal_selective"))
    calibrated.validate()



def test_additional_stationary_holdout_seeds_are_independent():
    root = Path(__file__).resolve().parents[1]
    seen = {41,42,43,44,45,901,9701,9702,9703}
    for seed in (9704,9705):
        cfg=RunConfig.load(root/"configs"/f"proposal_stationary_threshold_{seed}.json")
        assert cfg.seed == cfg.stream.training_seed == seed
        assert cfg.stream.transformation_seed == 100000+seed
        assert cfg.stream.scenario == "stationary"
        assert not cfg.detector.enabled
        assert cfg.bgd.backend == "original"
        assert cfg.diffusion.mode == "none"
        assert seed not in seen
        seen.add(seed)



def test_independent_audit_staging_seeds():
    root = Path(__file__).resolve().parents[1]
    for seed in (9706,9707):
        cfg=RunConfig.load(root/"configs"/f"proposal_stationary_audit_{seed}.json")
        assert cfg.seed == cfg.stream.training_seed == seed
        assert cfg.stream.transformation_seed == 100000+seed
        assert cfg.stream.scenario == "stationary"
        assert not cfg.detector.enabled
        assert cfg.diffusion.mode == "none"
        assert cfg.bgd.backend == "original"



def test_multiseed_budget_staging_configs():
    root=Path(__file__).resolve().parents[1]
    for seed in (9710,9711):
        cfg=RunConfig.load(root/"configs"/f"proposal_budget_validation_{seed}.json")
        assert cfg.seed == cfg.stream.training_seed == seed
        assert cfg.stream.transformation_seed == 100000+seed
        assert cfg.diffusion.mode=="none"
        assert not cfg.detector.enabled
        assert cfg.bgd.backend=="original"
        assert cfg.stream.scenario=="balanced"
        assert cfg.stream.total_steps==2000



def test_closed_loop_held_out_configs_are_distinct_and_loadable():
    root=Path(__file__).resolve().parents[1]
    for seed in (9720,9721):
        cfg=RunConfig.load(root/"configs"/f"proposal_stationary_closed_loop_{seed}.json")
        assert cfg.seed==seed==cfg.stream.training_seed
        assert cfg.stream.transformation_seed==100000+seed
        assert cfg.stream.scenario=="stationary"
        assert cfg.stream.total_steps==1000
        assert not cfg.detector.enabled
        assert cfg.detector.mode=="proposal_cusum"
        assert cfg.diffusion.mode=="none"  # Enabled later with frozen CLI evidence.
        assert cfg.bgd.backend=="original"
        assert cfg.model.source_architecture=="original"
        assert cfg.model.initialization=="legacy_xavier"


def test_source_first_audit_order_and_exact_resume_command():
    import subprocess
    root=Path(__file__).resolve().parents[1]
    script=root/"scripts"/"run_source_first_pipeline.sh"
    shell=script.read_text()
    subprocess.run(["bash","-n",str(script)],check=True)
    assert shell.index("audit-cusum") < shell.index("audit-closed-loop")
    assert shell.index("audit-closed-loop") < shell.index("calibrate-proposal-constant")
    assert '--closed-loop-audit "$CLOSED_LOOP"' in shell
    assert 'test -s "$CLOSED_LOOP"' in shell
    # Every staged single experiment must be safely resumable.
    assert "python -m drift_aware_bgd run \\" not in shell
    assert shell.count("python -m drift_aware_bgd ensure-run") >= 10



def test_primary_runs_all_planned_jobs_unless_explicitly_limited():
    import re
    from pathlib import Path
    script=(Path(__file__).resolve().parents[1]/
            "scripts"/"run_source_first_pipeline.sh").read_text()
    assert 'if [[ "$STAGE" == "proposal" ]]; then' in script
    assert re.search(r'if \[\[ "\$STAGE" == "proposal" \]\]; then\s*STAGE_LIMIT=0',
                     script)
    assert re.search(r'else\s*STAGE_LIMIT=1',script)
    assert '--limit "$STAGE_LIMIT"' in script


def test_run_plan_enforces_validation_after_every_newly_trained_job():
    from pathlib import Path
    cli=(Path(__file__).resolve().parents[1]/
         "src"/"drift_aware_bgd"/"cli.py").read_text()
    block=cli.split('if args.command == "run-plan":',1)[1].split(
        'if args.command == "smoke":',1)[0]
    assert 'verified = validate_run(out)' in block
    assert 'verified["config_digest"] != job.digest()' in block
    assert 'status": "completed_validated"' in block

def test_source_first_verification_smokes_use_checkpointed_namespace():
    from pathlib import Path
    script=(Path(__file__).resolve().parents[1]/
            "scripts"/"run_source_first_pipeline.sh").read_text()
    dollar=chr(36)
    assert "source_first_smoke/"+dollar+"{SOURCE_HASH}_checkpointed_v2" in script
    assert "source_first_foo_smoke/"+dollar+"{SOURCE_HASH}_checkpointed_v2" in script
