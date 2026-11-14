"""Parallel dispatcher never silently drops jobs or invents GPU availability."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest

from drift_aware_bgd.config import RunConfig
from drift_aware_bgd.experiments import write_plan
from drift_aware_bgd import parallel_dispatch


def _plan(tmp_path, count=4):
    base=RunConfig()
    jobs=[]
    for index in range(count):
        jobs.append(replace(base,seed=900+index,
            output_dir=str(tmp_path/"runs"/f"job_{index}")))
    path=tmp_path/"plan.jsonl"
    write_plan(jobs,path)
    return path


def test_parallel_assignments_are_deterministic_and_cover_every_job(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"a"*64)
    path=_plan(tmp_path,5)
    one=parallel_dispatch.plan_parallel_dispatch(path,device="cuda",
        gpu_ids=(0,2),max_jobs_per_device=1,expected_jobs=5)
    two=parallel_dispatch.plan_parallel_dispatch(path,device="cuda",
        gpu_ids=(0,2),max_jobs_per_device=1,expected_jobs=5)
    assert one==two
    assert one["slot_count"]==2
    assert [j["index"] for j in one["jobs"]]==list(range(5))
    assert [j["visible_gpu"] for j in one["jobs"]]==[0,2,0,2,0]
    assert all(j["static_state_lower_bound_bytes"]>0 for j in one["jobs"])
    assert not one["training_executed"]


def test_cpu_dispatch_runs_isolated_indexed_cli_without_downloads(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"b"*64)
    path=_plan(tmp_path,3)
    calls=[]
    def fake_run(argv,*,stdout,stderr,env,timeout,check):
        assert "--job-index" in argv and "--no-download" in argv
        assert "--plan-path" in argv
        assert env["CUDA_VISIBLE_DEVICES"]==""
        assert stderr is subprocess.STDOUT
        calls.append(int(argv[argv.index("--job-index")+1]))
        stdout.write("validated complete\n")
        return subprocess.CompletedProcess(argv,0)
    monkeypatch.setattr(parallel_dispatch.subprocess,"run",fake_run)
    output=tmp_path/"dispatch"
    report=parallel_dispatch.run_parallel_dispatch(
        path,output=output,device="cpu",expected_jobs=3)
    assert report["complete"] and report["passed_count"]==3
    assert calls==[0,1,2]
    assert sorted(int(x["index"]) for x in report["jobs"])==[0,1,2]
    assert (output/"dispatch_plan.json").is_file()
    assert (output/"dispatch_results.json").is_file()
    with pytest.raises(FileExistsError):
        parallel_dispatch.run_parallel_dispatch(
            path,output=output,device="cpu",expected_jobs=3)


def test_fail_fast_reports_failed_and_unstarted_jobs(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"c"*64)
    path=_plan(tmp_path,4)
    calls=[]
    def fake_run(argv,*,stdout,stderr,env,timeout,check):
        i=int(argv[argv.index("--job-index")+1])
        calls.append(i)
        stdout.write("test job\n")
        return subprocess.CompletedProcess(argv,17 if i==1 else 0)
    monkeypatch.setattr(parallel_dispatch.subprocess,"run",fake_run)
    output=tmp_path/"failed_dispatch"
    with pytest.raises(RuntimeError,match="incomplete"):
        parallel_dispatch.run_parallel_dispatch(path,output=output,device="cpu")
    report=json.loads((output/"dispatch_results.json").read_text())
    assert not report["complete"]
    assert report["passed_count"]==1
    assert report["not_passed_count"]==3
    assert calls==[0,1]
    assert [job["status"] for job in report["jobs"]]==[
        "passed","failed","not_started","not_started"]


def test_parallel_plan_mismatch_and_invalid_gpu_choice_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"c"*64)
    path=_plan(tmp_path,2)
    with pytest.raises(ValueError,match="Expected"):
        parallel_dispatch.plan_parallel_dispatch(path,expected_jobs=300)
    with pytest.raises(ValueError,match="distinct"):
        parallel_dispatch.plan_parallel_dispatch(path,device="cuda",gpu_ids=(1,1))
    with pytest.raises(ValueError,match="requires"):
        parallel_dispatch.plan_parallel_dispatch(path,device="cuda")
    with pytest.raises(ValueError,match="CPU"):
        parallel_dispatch.plan_parallel_dispatch(path,device="cpu",gpu_ids=(0,))
    with pytest.raises(ValueError):
        parallel_dispatch.plan_parallel_dispatch(path,max_jobs_per_device=0)


def test_invalid_requested_gpu_fails_before_log_directory_creation(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"c"*64)
    monkeypatch.setattr(parallel_dispatch,"_available_cuda_ids",lambda:(0,))
    path=_plan(tmp_path,2)
    out=tmp_path/"no_gpus"
    with pytest.raises(RuntimeError,match="Unavailable CUDA"):
        parallel_dispatch.run_parallel_dispatch(path,output=out,device="cuda",
                                                gpu_ids=(0,1))
    assert not out.exists()


def test_cpu_dry_run_does_not_spawn_processes(tmp_path,monkeypatch):
    monkeypatch.setattr(parallel_dispatch,"source_fingerprint",lambda:"d"*64)
    path=_plan(tmp_path,2)
    def cannot_run(*args,**kwargs):
        raise AssertionError("Dry-run must never execute")
    monkeypatch.setattr(parallel_dispatch.subprocess,"run",cannot_run)
    report=parallel_dispatch.run_parallel_dispatch(path,
        output=tmp_path/"not_written",device="cpu",dry_run=True)
    assert report["job_count"]==2
    assert not (tmp_path/"not_written").exists()
