"""Frozen adaptation targets must affect completed-run reuse identity."""
from dataclasses import replace
from pathlib import Path

import pytest

from drift_aware_bgd.cli import main
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan, validate_run
from drift_aware_bgd.training import train_run


def make_job(tmp_path):
    base = RunConfig()
    return replace(
        base,
        stream=replace(base.stream,name="synthetic",num_domains=2,
                       total_steps=8,transition_steps=2,batch_size=8,
                       validation_size=0,max_eval_examples=10),
        bgd=replace(base.bgd,mc_samples=1,prediction_samples=1),
        detector=replace(base.detector,warmup_steps=2),
        output_dir=str(tmp_path/"run"),device="cpu",
        evaluation_interval=4,checkpoint_interval=4)


def test_run_plan_cannot_reuse_different_reference_targets(tmp_path,monkeypatch):
    job=make_job(tmp_path)
    train_run(job, download=False, eval_split="validation",
              adaptation_targets={0:.8,1:.6})
    assert validate_run(job.output_dir)["valid"]
    plan=tmp_path/"plan.jsonl"
    write_plan([job],plan)
    with pytest.raises(ValueError,match="different frozen adaptation reference"):
        main(["run-plan","--plan-path",str(plan),"--limit","1",
              "--eval-split","validation"])

    from drift_aware_bgd import reference_targets
    monkeypatch.setattr(reference_targets,"load_adaptation_targets",
                        lambda path,config:{0:.9,1:.6})
    with pytest.raises(ValueError,match="different frozen adaptation reference"):
        main(["run-plan","--plan-path",str(plan),"--limit","1",
              "--eval-split","validation","--adaptation-targets","fake.json"])

    monkeypatch.setattr(reference_targets,"load_adaptation_targets",
                        lambda path,config:{1:.6,0:.8})
    # Order-independent canonical targets allow exact scientific reuse.
    main(["run-plan","--plan-path",str(plan),"--limit","1",
          "--eval-split","validation","--adaptation-targets","fake.json"])


def test_ensure_run_cannot_reuse_different_reference_targets(tmp_path,monkeypatch):
    job=make_job(tmp_path)
    config=tmp_path/"config.json"
    job.save(config)
    train_run(job,download=False,eval_split="validation",
              adaptation_targets={0:.8,1:.6})
    with pytest.raises(ValueError,match="different frozen adaptation reference"):
        main(["ensure-run","--config",str(config),"--eval-split","validation"])
    from drift_aware_bgd import reference_targets
    monkeypatch.setattr(reference_targets,"load_adaptation_targets",
                        lambda path,cfg:{0:.8,1:.6})
    main(["ensure-run","--config",str(config),"--eval-split","validation",
          "--adaptation-targets","fake.json"])
