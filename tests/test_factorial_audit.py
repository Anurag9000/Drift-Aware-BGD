"""Exact full-factorial RQ1 coverage rejects missing whole scientific factors."""
from dataclasses import replace
from itertools import product
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd.factorial_audit import (
    inspect_factorial,audit_predeclared_factorial,
)


RATES=(0,8)
SEVERITIES=("mild","strong")
SEEDS=(901,902)
METHODS=("none","selective")


def _jobs(tmp_path):
    base=RunConfig()
    jobs=[]
    for R,severity,seed,mode in product(
            RATES,SEVERITIES,SEEDS,METHODS):
        stream=replace(base.stream,name="synthetic",
            scenario="balanced",num_domains=2,total_steps=200,
            batch_size=16,transition_steps=R,severity=severity,
            training_seed=seed,transformation_seed=100000+seed)
        jobs.append(replace(base,seed=seed,stream=stream,
            diffusion=replace(base.diffusion,mode=mode),
            output_dir=str(tmp_path/f"R{R}_{severity}_s{seed}_{mode}")))
    return jobs


def _audit(jobs):
    return inspect_factorial(jobs,rates=RATES,
        severities=SEVERITIES,seeds=SEEDS,methods=METHODS,
        require_source_original=False)


def test_all_declared_rq1_cells_complete_and_paired(tmp_path):
    jobs=_jobs(tmp_path)
    report=_audit(jobs)
    assert report["complete"],report["problems"]
    assert report["expected_jobs"]==16
    assert report["observed_jobs"]==16
    assert report["missing_cells"]==[]
    assert report["unique_protocol_count"]==1
    assert report["observed_by_method"]=={"none":8,"selective":8}
    assert report["observed_by_R"]=={"0":8,"8":8}
    plan=tmp_path/"factorial.jsonl"
    write_plan(jobs,plan)
    frozen=audit_predeclared_factorial(plan,
        output=tmp_path/"factorial_audit.json",
        rates=RATES,severities=SEVERITIES,seeds=SEEDS,methods=METHODS,
        require_source_original=False)
    assert frozen["complete"]
    assert len(frozen["plan_sha256"])==64
    # Crucial for source-first pipeline idempotence.
    assert json.loads((tmp_path/"factorial_audit.json").read_text())==frozen


def test_missing_entire_rate_or_severity_is_detected_not_just_pairing(tmp_path):
    for filtered in (
        [x for x in _jobs(tmp_path) if x.stream.transition_steps!=8],
        [x for x in _jobs(tmp_path) if x.stream.severity!="strong"],
    ):
        result=_audit(filtered)
        assert not result["complete"]
        assert result["missing_cells"]
        assert any("missing predeclared" in x for x in result["problems"])


def test_different_rng_sources_for_one_method_are_forbidden(tmp_path):
    jobs=_jobs(tmp_path)
    index=next(i for i,x in enumerate(jobs)
        if x.diffusion.mode=="selective")
    wrong=jobs[index]
    jobs[index]=replace(wrong,stream=replace(
        wrong.stream,transformation_seed=wrong.seed+777))
    result=_audit(jobs)
    assert not result["complete"]
    assert any("paired training/transform seeds" in x
               for x in result["problems"])


def test_unregistered_factor_and_extra_job_are_rejected(tmp_path):
    jobs=_jobs(tmp_path)
    extra=replace(jobs[0],seed=903,
        stream=replace(jobs[0].stream,
            training_seed=903,transformation_seed=100903),
        output_dir=str(tmp_path/"extra_seed"))
    result=_audit(jobs+[extra])
    assert not result["complete"]
    assert any("unexpected factorial cell" in x for x in result["problems"])


def test_method_specific_model_or_data_protocol_cannot_be_conflated(tmp_path):
    jobs=_jobs(tmp_path)
    jobs[0]=replace(jobs[0],
        model=replace(jobs[0].model,hidden_dim=32))
    result=_audit(jobs)
    assert not result["complete"]
    assert result["unique_protocol_count"]==2


def test_failed_factorial_writes_diagnostic_but_exits_unsuccessfully(tmp_path):
    plan=tmp_path/"incomplete.jsonl"
    write_plan(_jobs(tmp_path)[:-1],plan)
    out=tmp_path/"diagnosis.json"
    with pytest.raises(ValueError,match="incomplete or confounded"):
        audit_predeclared_factorial(plan,output=out,
            rates=RATES,severities=SEVERITIES,seeds=SEEDS,
            methods=METHODS,require_source_original=False)
    document=json.loads(out.read_text())
    assert not document["complete"]
    assert document["expected_jobs"]==16
    assert len(document["missing_cells"])==1


def test_primary_protocol_guard_refuses_exploratory_model(tmp_path):
    result=inspect_factorial(_jobs(tmp_path),rates=RATES,
        severities=SEVERITIES,seeds=SEEDS,methods=METHODS,
        require_source_original=True)
    assert not result["complete"]
    assert any("wrong original-BGD" in item for item in result["problems"])
