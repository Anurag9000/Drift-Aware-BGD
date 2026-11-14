"""Freeze complete nominal environment schedules without touching training data."""
from dataclasses import replace
import json

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd.schedule_bundle import (
    inspect_full_schedule,freeze_schedule_bundle,verify_schedule_bundle,
)


def _configs(tmp_path):
    base=RunConfig()
    stream=replace(base.stream,name="synthetic",scenario="balanced",
                   num_domains=2,total_steps=120,batch_size=8,
                   transition_steps=4,severity="strong")
    jobs=[]
    for seed in (901,902):
        for method in ("none","selective"):
            jobs.append(replace(
                base,seed=seed,diffusion=replace(base.diffusion,mode=method),
                stream=replace(stream,training_seed=seed,
                               transformation_seed=100000+seed),
                output_dir=str(tmp_path/f"seed_{seed}_{method}")))
    return jobs


def test_all_paired_methods_and_seeds_share_one_exact_environment(tmp_path):
    jobs=_configs(tmp_path)
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    out=tmp_path/"schedule.json"
    frozen=freeze_schedule_bundle(plan,output=out,expected_jobs=4)
    assert frozen["job_count"]==4
    assert frozen["unique_schedule_count"]==1
    item=frozen["groups"][0]
    assert item["plan_job_indices"]==[0,1,2,3]
    assert item["schedule"]["total_steps"]==120
    assert item["schedule"]["source_exposure_counts"]==[480,480]
    assert item["schedule"]["transition_steps"]==4
    assert item["schedule"]["hold_steps"]==116
    assert frozen["training_executed"] is False
    receipt=verify_schedule_bundle(plan,out,expected_jobs=4)
    assert receipt["valid"]
    assert receipt["job_count"]==4
    assert len(receipt["schedule_receipt_sha256"])==64
    with pytest.raises(FileExistsError):
        freeze_schedule_bundle(plan,output=out,expected_jobs=4)


def test_same_seed_different_rate_has_separately_frozen_trajectory(tmp_path):
    jobs=_configs(tmp_path)[:2]
    different=replace(jobs[0],stream=replace(jobs[0].stream,
                           transition_steps=8),
                      output_dir=str(tmp_path/"different_rate"))
    plan=tmp_path/"mixed_rates.jsonl"
    write_plan(jobs+[different],plan)
    frozen=freeze_schedule_bundle(plan,
        output=tmp_path/"mixed_rates_schedule.json",expected_jobs=3)
    assert frozen["unique_schedule_count"]==2
    assert len({group["schedule"]["full_trajectory_sha256"]
                for group in frozen["groups"]})==2


def test_forged_or_truncated_schedule_evidence_is_not_accepted(tmp_path):
    plan=tmp_path/"plan.jsonl"
    write_plan(_configs(tmp_path),plan)
    path=tmp_path/"frozen_schedules.json"
    freeze_schedule_bundle(plan,output=path)
    source=json.loads(path.read_text())
    forged=json.loads(json.dumps(source))
    forged["groups"][0]["schedule"]["mean_true_rate"]+=.05
    path.write_text(json.dumps(forged))
    with pytest.raises(ValueError,match="changed"):
        verify_schedule_bundle(plan,path)
    path.write_text(json.dumps(source))
    assert verify_schedule_bundle(plan,path)["valid"]


def test_historical_paper_profile_counts_expected_multinomial_exposure():
    cfg=RunConfig()
    stream=replace(cfg.stream,scenario="paper_profile",name="permuted",
                   num_domains=2,total_steps=400,batch_size=16,
                   transition_steps=0)
    record=inspect_full_schedule(stream)
    assert record["total_steps"]==400
    assert sum(record["source_exposure_counts"])==pytest.approx(6400)
    assert record["nominal_rate_measure"]==(
        "latent_source_id_total_variation_per_batch")
    assert len(record["full_trajectory_sha256"])==64
    assert record["event_boundaries"]


def test_missing_job_and_changed_plan_are_refused(tmp_path):
    jobs=_configs(tmp_path)
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    out=tmp_path/"receipt.json"
    freeze_schedule_bundle(plan,output=out)
    with pytest.raises(ValueError,match="expected job count"):
        verify_schedule_bundle(plan,out,expected_jobs=5)
    second=tmp_path/"shorter_plan.jsonl"
    write_plan(jobs[:-1],second)
    with pytest.raises(ValueError,match="changed"):
        verify_schedule_bundle(second,out)


def test_schedule_proof_reaches_gpu_dispatch_without_executing_models(
        tmp_path,monkeypatch):
    from drift_aware_bgd import parallel_dispatch as dispatcher
    import drift_aware_bgd.schedule_bundle as schedules
    # Code-source fingerprints are the same immutable source revision.
    monkeypatch.setattr(dispatcher,"source_fingerprint",lambda:"f"*64)
    monkeypatch.setattr(schedules,"source_fingerprint",lambda:"f"*64)
    jobs=_configs(tmp_path)
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    schedule=tmp_path/"schedule_receipt.json"
    freeze_schedule_bundle(plan,output=schedule,expected_jobs=4)
    result=dispatcher.run_parallel_dispatch(
        plan,output=tmp_path/"preview",device="cpu",
        schedule_receipt=schedule,expected_jobs=4,dry_run=True)
    assert result["job_count"]==4
    assert result["frozen_environment_schedule"]["unique_schedules"]==1
    assert result["frozen_environment_schedule"]["covered_jobs"]==4
    assert not (tmp_path/"preview").exists()


def test_schedule_receipt_rejects_replacing_method_science_before_launch(
        tmp_path,monkeypatch):
    import drift_aware_bgd.schedule_bundle as schedules
    from drift_aware_bgd import parallel_dispatch as dispatcher
    monkeypatch.setattr(dispatcher,"source_fingerprint",lambda:"f"*64)
    monkeypatch.setattr(schedules,"source_fingerprint",lambda:"f"*64)
    jobs=_configs(tmp_path)
    plan=tmp_path/"plan.jsonl"
    write_plan(jobs,plan)
    receipt=tmp_path/"schedule.json"
    freeze_schedule_bundle(plan,output=receipt)
    mutated=replace(jobs[0],stream=replace(jobs[0].stream,
                   severity="mild"),
                    output_dir=str(tmp_path/"changed"))
    changed=tmp_path/"changed_plan.jsonl"
    write_plan([mutated]+jobs[1:],changed)
    with pytest.raises(ValueError,match="changed"):
        dispatcher.run_parallel_dispatch(
            changed,output=tmp_path/"blocked",device="cpu",
            schedule_receipt=receipt,expected_jobs=4,dry_run=True)
    assert not (tmp_path/"blocked").exists()
