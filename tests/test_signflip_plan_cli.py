"""CLI must derive actual plan-family dimensions before any GPU work."""
import json
from dataclasses import replace

import pytest

from drift_aware_bgd.cli import main
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd.study_planner import plan_study


def _args(tmp_path):
    base=replace(RunConfig(),output_dir=str(tmp_path/"runs"))
    plan=tmp_path/"dry_run.jsonl"
    write_plan(plan_study(base,study="transients",seeds=(901,902)),plan)
    return [
        "signflip-plan-preflight","--plan-path",str(plan),
        "--control","none","--treatments","constant,uniform,selective",
        "--metrics","prequential_nll,final_mean_accuracy",
        "--expected-jobs","32","--expected-conditions","4",
        "--expected-hypotheses","24",
    ]


def test_cli_prints_verified_plan_dimensions_without_training(tmp_path,capsys):
    main(_args(tmp_path))
    result=json.loads(capsys.readouterr().out)
    assert result["planned_jobs"]==32
    assert result["conditions"]==4
    assert result["hypothesis_family_size"]==24
    assert result["paired_seed_count_min"]==2
    assert not result["all_conditions_estimator_holm_reachable"]


def test_strict_holm_refuses_unattainable_frozen_plan(tmp_path):
    with pytest.raises(RuntimeError,match="Holm-corrected"):
        main(_args(tmp_path)+["--strict-holm"])


def test_wrong_declared_family_cannot_be_silently_used(tmp_path):
    args=_args(tmp_path)
    args[-1]="90"
    with pytest.raises(ValueError,match="statistical hypotheses"):
        main(args)
