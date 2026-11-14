from dataclasses import replace
import pytest
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd.plan_preflight import inspect_job,preflight_plan
from drift_aware_bgd.study_planner import plan_study


def test_exposure_balanced_primary_style_preflight():
    cfg=replace(RunConfig(),stream=replace(RunConfig().stream,
        num_domains=3,total_steps=18,batch_size=8,transition_steps=2))
    report=inspect_job(cfg)
    assert report["total_examples"]==144
    assert report["scheduled_exposure_counts"]==[48,48,48]
    assert report["exactly_exposure_balanced"]
    assert report["evaluation_checkpoints"]>=2


def test_nonbalanced_fixed_hold_is_explicitly_labeled():
    cfg=replace(RunConfig(),stream=replace(RunConfig().stream,
        scenario="fixed_hold",num_domains=3,total_steps=16,batch_size=10,
        transition_steps=2,fixed_hold_steps=4))
    report=inspect_job(cfg)
    assert report["scheduled_exposure_counts"]==[50,60,50]
    assert not report["exactly_exposure_balanced"]


def test_recurrence_preflight_recognizes_return_events():
    cfg=replace(RunConfig(),stream=replace(RunConfig().stream,
        scenario="custom_visits",num_domains=3,total_steps=14,
        batch_size=8,transition_steps=2,
        visit_domains=(0,1,0),visit_holds=(3,4,3)))
    report=inspect_job(cfg)
    assert report["transition_events"]==2
    assert report["first_acquisition_checkpoints"]==[3,9,None]


def test_manifest_preflight_rejects_wrong_count_and_duplicate_output(tmp_path):
    jobs=plan_study(replace(RunConfig(),output_dir=str(tmp_path/"runs")),
                    study="transients",seeds=(901,),
                    methods=("none","selective"))
    path=tmp_path/"study.jsonl"
    write_plan(jobs,path)
    report=preflight_plan(path,expected_jobs=8)
    assert report["job_count"]==8
    with pytest.raises(ValueError,match="Expected"):
        preflight_plan(path,expected_jobs=9)
    dupe=tmp_path/"duplicate.jsonl"
    write_plan([jobs[0],jobs[0]],dupe)
    with pytest.raises(ValueError,match="same output directory"):
        preflight_plan(dupe)
