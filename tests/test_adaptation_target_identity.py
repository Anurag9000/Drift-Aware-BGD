from dataclasses import replace
import json
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.evaluation_targets import canonical_targets
from drift_aware_bgd.experiments import validate_run
from drift_aware_bgd.training import train_run


def test_evaluator_reference_canonicalization():
    assert canonical_targets({1:.5,0:1},2)==canonical_targets({0:1.0,1:.5},2)
    with pytest.raises(ValueError):
        canonical_targets({0:float("nan")},2)
    with pytest.raises(ValueError):
        canonical_targets({8:.4},2)


def _tiny(tmp_path):
    base=RunConfig()
    return replace(base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
          total_steps=8,transition_steps=2,batch_size=8,validation_size=0,
          max_eval_examples=12),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        output_dir=str(tmp_path/"run"),device="cpu",
        evaluation_interval=4,checkpoint_interval=4)


def test_resume_rejects_changed_evaluator_targets(tmp_path):
    cfg=_tiny(tmp_path)
    train_run(cfg,download=False,adaptation_targets={0:.6,1:.7},stop_after=4)
    with pytest.raises(ValueError,match="reference targets differ"):
        train_run(cfg,download=False,adaptation_targets={0:.9,1:.7},resume=True)
    full=train_run(cfg,download=False,adaptation_targets={0:.6,1:.7},resume=True)
    assert full["status"]=="completed"
    assert validate_run(cfg.output_dir)["valid"]


def test_final_adaptation_report_rechecked(tmp_path):
    cfg=_tiny(tmp_path)
    train_run(cfg,download=False,adaptation_targets={0:.6,1:.7})
    assert validate_run(cfg.output_dir)["valid"]
    path=tmp_path/"run"/"summary.json"
    summary=json.loads(path.read_text())
    summary["adaptation"]["events"][0]["adaptation_delay"]=999
    path.write_text(json.dumps(summary))
    report=validate_run(cfg.output_dir)
    assert not report["valid"]
    assert any("Adaptation summary" in msg for msg in report["problems"])
