"""Budget estimator and immutable source integrity."""
from dataclasses import replace
import json
import math
import pytest

from drift_aware_bgd.constant_budget import (
    freeze_proposal_constant_budget, load_proposal_constant_budget)
from drift_aware_bgd.config import RunConfig

CAL={k:{"median":0.0,"mad":1.0,"scale_floor":0.01}
     for k in ("surprise","kl","conflict")}


def make_validation(root, *, steps=6, seed=9702, q_values=None,
                    split="validation", method="proposal_selective",
                    fingerprint=None):
    root.mkdir()
    if fingerprint is None:
        from drift_aware_bgd.provenance import source_fingerprint
        fingerprint=source_fingerprint()
    if q_values is None:
        q_values=[0.000001,0.0000015,0.000002,0.0000005,0.0,0.0000015]
    base=RunConfig()
    cfg=replace(base,seed=seed,
        model=replace(base.model,source_architecture="original",
                      initialization="legacy_xavier"),
        bgd=replace(base.bgd,backend="original"),
        stream=replace(base.stream,scenario="stationary",
                       total_steps=steps,training_seed=seed),
        diffusion=replace(base.diffusion,mode=method),
        detector=replace(base.detector,mode="proposal_cusum",enabled=True,
                         calibration=CAL,calibration_sha256="a"*64,
                         audit_sha256="b"*64,audit_empirically_passed=True,
                         closed_loop_audit_sha256="c"*64,
                         closed_loop_empirically_passed=True,
                         thresholds_calibrated=True,
                         threshold_holdout_runs=3,threshold_holdout_steps=3000))
    cfg.validate()
    (root/"manifest.json").write_text(json.dumps({
        "status":"completed","config":cfg.as_dict(),
        "evaluation_split":split,"config_digest":cfg.digest(),
        "code_fingerprint":fingerprint,
    }))
    (root/"summary.json").write_text(json.dumps({
        "status":"completed","completed_steps":steps,
        "code_fingerprint":fingerprint,
    }))
    (root/"prequential.jsonl").write_text("".join(
        json.dumps({"step":i,"added_variance_mean":q})+"\n"
        for i,q in enumerate(q_values,1)))
    return root


def config_of(root):
    return RunConfig.from_dict(json.loads(
        (root/"manifest.json").read_text())["config"])


def test_exact_injected_variance_budget(tmp_path):
    run=make_validation(tmp_path/"calibration")
    artifact=freeze_proposal_constant_budget(
        [str(run)],str(tmp_path/"frozen.json"),minimum_steps=6)
    cfg=config_of(run)
    control=load_proposal_constant_budget(str(tmp_path/"frozen.json"),cfg)
    expected=sum([1,1.5,2,.5,0,1.5])*1e-6/6
    actual=cfg.bgd.std_init**2*min(cfg.diffusion.max_added_variance_ratio,
                                    cfg.diffusion.strength*control.constant_level)
    assert math.isclose(actual,expected,rel_tol=1e-8)
    assert control.constant_budget_source_runs==1
    assert control.constant_budget_source_steps==6
    assert artifact["source_run_count"]==1


@pytest.mark.parametrize("changes",[
    {"seed":41},{"split":"test"},{"method":"none"},
    {"q_values":[.01]*6},{"q_values":[float("nan")]*6},
    {"steps":7},
])
def test_invalid_budget_sources_rejected(tmp_path,changes):
    run=make_validation(tmp_path/"calibration",**changes)
    with pytest.raises((ValueError,TypeError)):
        freeze_proposal_constant_budget(
            [str(run)],str(tmp_path/"budget.json"),minimum_steps=6)


def test_frozen_budget_parameters_must_match(tmp_path):
    run=make_validation(tmp_path/"calibration")
    freeze_proposal_constant_budget(
        [str(run)],str(tmp_path/"frozen.json"),minimum_steps=6)
    cfg=config_of(run)
    cfg=replace(cfg,diffusion=replace(cfg.diffusion,strength=0.1))
    with pytest.raises(ValueError):
        load_proposal_constant_budget(str(tmp_path/"frozen.json"),cfg)


def test_frozen_budget_never_overwritten(tmp_path):
    run=make_validation(tmp_path/"calibration")
    path=str(tmp_path/"frozen.json")
    freeze_proposal_constant_budget([str(run)],path,minimum_steps=6)
    with pytest.raises(FileExistsError):
        freeze_proposal_constant_budget([str(run)],path,minimum_steps=6)


def test_budget_rejects_duplicate_stochastic_seed(tmp_path):
    run1=make_validation(tmp_path/"a",seed=9702)
    run2=make_validation(tmp_path/"b",seed=9702)
    with pytest.raises(ValueError,match="reused"):
        freeze_proposal_constant_budget(
            [str(run1),str(run2)],str(tmp_path/"frozen.json"),minimum_steps=6)


def test_multiseed_budget_matches_mean_of_all_injected_variances(tmp_path):
    paths=[make_validation(tmp_path/f"source_{seed}",seed=seed)
           for seed in (9702,9710,9711)]
    result=freeze_proposal_constant_budget(
        [str(p) for p in paths],str(tmp_path/"frozen.json"),minimum_steps=18)
    assert result["source_run_count"]==3
    assert result["num_validation_steps"]==18
    assert result["between_run_mean_variance_range"]==0
    assert len(result["per_source_mean_added_variance"])==3



def test_constant_budget_rejects_changed_closed_loop_audit(tmp_path):
    source=make_validation(tmp_path/"s")
    frozen=tmp_path/"budget.json"
    payload=freeze_proposal_constant_budget([str(source)],str(frozen),
                                            minimum_steps=6)
    assert payload["closed_loop_audit_sha256"] == "c"*64
    cfg=config_of(source)
    wrong=replace(cfg, detector=replace(cfg.detector,
                  closed_loop_audit_sha256="d"*64))
    with pytest.raises(ValueError, match="closed-loop"):
        load_proposal_constant_budget(str(frozen),wrong)
