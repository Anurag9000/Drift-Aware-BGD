"""A valid artifact for configuration B must never count for planned A."""
from dataclasses import replace
from pathlib import Path
import json
import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.training import train_run
from drift_aware_bgd.experiments import (
    write_plan, validate_run, aggregate)
from drift_aware_bgd.cli import main


def _tiny(tmp_path):
    cfg = RunConfig()
    return replace(cfg,
        stream=replace(cfg.stream, name="synthetic", num_domains=2,
            total_steps=8, transition_steps=2, batch_size=8,
            validation_size=0, max_eval_examples=20),
        bgd=replace(cfg.bgd, mc_samples=1, prediction_samples=1),
        detector=replace(cfg.detector, warmup_steps=2),
        evaluation_interval=4, checkpoint_interval=4,
        device="cpu", output_dir=str(tmp_path/"actual_run"))


def test_completed_valid_wrong_config_is_not_reused_or_aggregated(tmp_path):
    actual = _tiny(tmp_path)
    report=train_run(actual, eval_split="test")
    assert report["status"]=="completed"
    assert validate_run(actual.output_dir)["valid"]

    # Same directory, different scientifically meaningful diffusion policy.
    expected=replace(actual, diffusion=replace(actual.diffusion, mode="constant"))
    assert actual.output_dir == expected.output_dir
    assert actual.digest() != expected.digest()
    plan=tmp_path/"planned_jobs.jsonl"
    write_plan([expected], plan)

    with pytest.raises(ValueError, match="DIFFERENT planned"):
        main(["run-plan", "--plan-path", str(plan), "--limit", "1",
              "--eval-split", "test"])

    result=aggregate(plan, tmp_path/"aggregate")
    assert result["validated"]==0
    assert result["invalid"]==1
    audit=json.loads((tmp_path/"aggregate"/"audit.json").read_text())
    assert any("different planned configuration" in str(row)
               for row in audit["invalid_or_incomplete_jobs"])


def test_valid_matching_config_is_accepted_by_plan_and_aggregate(tmp_path):
    actual=_tiny(tmp_path)
    train_run(actual, eval_split="test")
    plan=tmp_path/"plan.jsonl"
    write_plan([actual], plan)
    main(["run-plan", "--plan-path", str(plan), "--limit", "1",
          "--eval-split", "test"])
    result=aggregate(plan, tmp_path/"aggregate")
    assert result["validated"]==1
    assert result["invalid"]==0



def test_run_plan_refuses_corrupt_completed_result_even_with_checkpoint(tmp_path):
    actual=_tiny(tmp_path)
    train_run(actual,eval_split="test")
    plan=tmp_path/"plan.jsonl"
    write_plan([actual],plan)
    output=Path(actual.output_dir)
    assert (output/"training_checkpoint.pt").exists()
    trace=output/"prequential.jsonl"
    original=trace.read_bytes()
    trace.write_text(trace.read_text().splitlines()[0]+"\n")
    with pytest.raises(ValueError,match="Completed planned result"):
        main(["run-plan","--plan-path",str(plan),
              "--eval-split","test","--limit","1"])
    assert trace.read_bytes()!=original
    assert len(trace.read_text().splitlines())==1


def test_run_plan_rejects_negative_job_limit(tmp_path):
    with pytest.raises(ValueError,match="--limit must be nonnegative"):
        main(["run-plan","--plan-path",str(tmp_path/"unused.jsonl"),
              "--limit","-1"])
