"""Bounded parallel execution of predeclared, independently resumable jobs.

Runs the existing CLI's *single-index run-plan* method in isolated subprocesses.
No alternate model-learning code path exists here. One worker per GPU by
default, fail-closed output locking, no uncontrolled concurrent downloads.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Sequence

from .config import RunConfig
from .experiments import read_plan
from .resource_preflight import static_resource_estimate
from .provenance import source_fingerprint


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class JobAssignment:
    index: int
    config_digest: str
    output_dir: str
    device_type: str
    device_slot: int
    visible_gpu: int | None
    static_state_lower_bound_bytes: int


def plan_parallel_dispatch(
    plan_path: str | Path, *, device: str = "cpu",
    gpu_ids: tuple[int,...] = (), max_jobs_per_device: int = 1,
    expected_jobs: int | None = None,
) -> dict:
    """Deterministic binning only; NO GPU discovery, data fetch or training."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("Parallel dispatch requires explicit cpu or cuda")
    if (isinstance(max_jobs_per_device,bool) or
            not isinstance(max_jobs_per_device,int) or
            max_jobs_per_device<1 or max_jobs_per_device>8):
        raise ValueError("Jobs per accelerator must be an integer 1..8")
    gpu_ids=tuple(gpu_ids)
    if device=="cuda":
        if (not gpu_ids or len(set(gpu_ids))!=len(gpu_ids) or
                any(isinstance(x,bool) or not isinstance(x,int) or x<0
                    for x in gpu_ids)):
            raise ValueError("CUDA requires distinct nonnegative physical GPU indices")
    elif gpu_ids:
        raise ValueError("CPU plans must not specify CUDA GPU indices")
    plan=Path(plan_path)
    jobs=read_plan(plan)
    if not jobs:
        raise ValueError("Cannot dispatch an empty scientific experiment plan")
    if expected_jobs is not None and (isinstance(expected_jobs,bool) or
            not isinstance(expected_jobs,int) or expected_jobs<1 or
            expected_jobs!=len(jobs)):
        raise ValueError("Expected full job count does not match frozen plan")
    slots=(list(gpu_ids) if device=="cuda" else [None])
    slots=[gpu for gpu in slots for _ in range(max_jobs_per_device)]
    normalized_output=set()
    assignments=[]
    for index,job in enumerate(jobs):
        job.validate()
        if job.device not in {"auto",device}:
            raise ValueError("Planned job device disagrees with requested device")
        out=str(Path(job.output_dir).resolve())
        if out in normalized_output:
            raise ValueError("Multiple jobs would write the same directory")
        normalized_output.add(out)
        state=static_resource_estimate(job)
        slot=index%len(slots)
        assignments.append(JobAssignment(
            index=index,config_digest=job.digest(),
            output_dir=out,device_type=device,
            device_slot=slot,visible_gpu=slots[slot],
            static_state_lower_bound_bytes=
                state["static_parameter_and_optimizer_lower_bound_bytes"]))
    return {
        "schema":"drift-bgd-parallel-dispatch-v1",
        "plan_path":str(plan.resolve()),
        "plan_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
        "source_fingerprint":source_fingerprint(),
        "device":device,"gpu_ids":gpu_ids,
        "max_jobs_per_device":max_jobs_per_device,
        "slot_count":len(slots),
        "job_count":len(jobs),
        "jobs":[asdict(x) for x in assignments],
        "resource_caveat":(
            "Static FP32 model+optimizer state is a LOWER BOUND, "
            "not predicted peak GPU memory or safe oversubscription"),
        "training_executed":False,
    }


def _available_cuda_ids() -> tuple[int,...]:
    import torch
    if not torch.cuda.is_available():
        return ()
    return tuple(range(torch.cuda.device_count()))


def _verify_device_availability(spec: dict) -> None:
    if spec["device"]=="cuda":
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,""):
            raise ValueError(
                "Unset parent CUDA_VISIBLE_DEVICES before specifying physical "
                "--gpu-ids; masked device indices are ambiguous")
        available=set(_available_cuda_ids())
        missing=set(spec["gpu_ids"])-available
        if missing:
            raise RuntimeError(f"Unavailable CUDA devices: {sorted(missing)}")


def _validate_child_output(assignment: dict) -> None:
    """Independent parent-side result integrity, never trust exit code alone."""
    from .experiments import validate_run
    output=Path(assignment["output_dir"])
    audit=validate_run(output)
    if (audit.get("valid") is not True or
            audit.get("source_code_matches_current") is not True or
            audit.get("config_digest")!=assignment["config_digest"]):
        details="; ".join(str(x) for x in audit.get("problems",[]))
        raise ValueError(
            f"Worker returned success without matching validated evidence: "
            f"{output} ({details})")


def _run_worker(assignment: dict, *, spec: dict, logs_dir: Path,
                data_root: str, eval_split: str, timeout: int | None) -> dict:
    index=assignment["index"]
    log=logs_dir/f"job_{index:05d}_{assignment['config_digest'][:12]}.log"
    argv=[sys.executable,"-m","drift_aware_bgd","run-plan",
          "--plan-path",spec["frozen_plan_path"],
          "--job-index",str(index),
          "--data-root",data_root,
          "--eval-split",eval_split,
          "--no-download"]
    env=os.environ.copy()
    if assignment["device_type"]=="cpu":
        env["CUDA_VISIBLE_DEVICES"]=""
    else:
        env["CUDA_VISIBLE_DEVICES"]=str(assignment["visible_gpu"])
    started=_utc()
    elapsed=time.monotonic()
    try:
        with log.open("x",encoding="utf-8") as handle:
            completed=subprocess.run(argv,stdout=handle,stderr=subprocess.STDOUT,
                                     env=env,timeout=timeout,check=False)
        verified=False
        verification_error=None
        if completed.returncode==0:
            try:
                _validate_child_output(assignment)
                verified=True
            except (ValueError,KeyError,TypeError,OSError) as exc:
                verification_error=str(exc)
        status=("passed" if completed.returncode==0 and verified else
                "verification_failed" if completed.returncode==0 else "failed")
        result={"index":index,"status":status,
                "returncode":completed.returncode,"assigned_device":
                    assignment["visible_gpu"],"log":str(log),
                "started_at":started,"finished_at":_utc(),
                "elapsed_seconds":time.monotonic()-elapsed,
                "parent_validated":verified}
        if verification_error is not None:
            result["verification_error"]=verification_error
        return result
    except subprocess.TimeoutExpired:
        return {"index":index,"status":"timeout","returncode":None,
                "assigned_device":assignment["visible_gpu"],"log":str(log),
                "started_at":started,"finished_at":_utc(),
                "elapsed_seconds":time.monotonic()-elapsed}
    except (OSError,ValueError) as exc:
        return {"index":index,"status":"runner_error","returncode":None,
                "assigned_device":assignment["visible_gpu"],"log":str(log),
                "error":str(exc),"started_at":started,"finished_at":_utc(),
                "elapsed_seconds":time.monotonic()-elapsed}


def run_parallel_dispatch(
    plan_path: str | Path, *, output: str | Path,
    device: str="cpu",gpu_ids: tuple[int,...]=(),
    max_jobs_per_device: int=1,expected_jobs: int | None=None,
    data_root: str="data",eval_split: str="validation",
    timeout_seconds: int | None=None,dry_run: bool=False,
    dataset_receipt: str | Path | None=None,
    schedule_receipt: str | Path | None=None,
) -> dict:
    """Execute bounded, isolated, predeclared jobs or inspect assignments."""
    if eval_split not in {"validation","test"}:
        raise ValueError("Evaluation split must be validation or test")
    if timeout_seconds is not None and (
            isinstance(timeout_seconds,bool) or
            not isinstance(timeout_seconds,int) or timeout_seconds<1):
        raise ValueError("Timeout must be a positive integer number of seconds")
    if not isinstance(dry_run,bool):
        raise ValueError("dry_run must be a boolean")
    spec=plan_parallel_dispatch(plan_path,device=device,gpu_ids=gpu_ids,
            max_jobs_per_device=max_jobs_per_device,
            expected_jobs=expected_jobs)
    spec["eval_split"]=eval_split
    spec["data_root"]=data_root
    if dataset_receipt is not None:
        from .dataset_preparation import verify_dataset_preparation
        evidence=verify_dataset_preparation(
            spec["plan_path"],dataset_receipt,data_root=data_root)
        spec["dataset_preparation"]={
            "receipt_path":str(Path(dataset_receipt).resolve()),
            "receipt_sha256":evidence["dataset_receipt_sha256"],
            "prepared_groups":evidence["prepared_groups"],
            "planned_jobs":evidence["planned_jobs"],
        }
    else:
        spec["dataset_preparation"]=None
    if schedule_receipt is not None:
        from .schedule_bundle import verify_schedule_bundle
        schedule_proof=verify_schedule_bundle(
            spec["plan_path"],schedule_receipt,
            expected_jobs=spec["job_count"])
        spec["frozen_environment_schedule"]={
            "receipt_path":str(Path(schedule_receipt).resolve()),
            "receipt_sha256":schedule_proof["schedule_receipt_sha256"],
            "unique_schedules":schedule_proof["unique_schedule_count"],
            "covered_jobs":schedule_proof["job_count"],
        }
    else:
        spec["frozen_environment_schedule"]=None
    if dry_run:
        return spec
    _verify_device_availability(spec)
    out=Path(output)
    if out.exists():
        raise FileExistsError(f"Parallel dispatch output already exists: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    lock_path=Path(spec["plan_path"]+".dispatch.lock")
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another dispatcher is operating on this plan") from exc
        if out.exists():
            raise FileExistsError("Dispatch output claimed while acquiring lock")
        out.mkdir()
        copied_plan=out/"frozen_plan.jsonl"
        shutil.copyfile(spec["plan_path"],copied_plan)
        copied_sha=hashlib.sha256(copied_plan.read_bytes()).hexdigest()
        if copied_sha!=spec["plan_sha256"]:
            raise ValueError("Experiment plan changed during immutable dispatch preparation")
        spec["frozen_plan_path"]=str(copied_plan.resolve())
        logs_dir=out/"logs"
        logs_dir.mkdir()
        (out/"dispatch_plan.json").write_text(
            json.dumps(spec,sort_keys=True,indent=2,allow_nan=False)+"\n")
        stop=threading.Event()
        reports=[]
        guard=threading.Lock()
        jobs_by_slot=[[] for _ in range(spec["slot_count"])]
        for item in spec["jobs"]:
            jobs_by_slot[item["device_slot"]].append(item)

        def worker(items: list[dict]):
            local=[]
            for item in items:
                if stop.is_set():
                    local.append({"index":item["index"],"status":"not_started",
                                  "reason":"Other worker failed"})
                    continue
                result=_run_worker(item,spec=spec,logs_dir=logs_dir,
                                   data_root=data_root,eval_split=eval_split,
                                   timeout=timeout_seconds)
                local.append(result)
                if result["status"]!="passed":
                    stop.set()
            with guard:
                reports.extend(local)

        try:
            with ThreadPoolExecutor(max_workers=spec["slot_count"]) as pool:
                futures=[pool.submit(worker,bucket) for bucket in jobs_by_slot]
                for future in futures:
                    future.result()
        finally:
            reports.sort(key=lambda x:x["index"])
            if len(reports)!=spec["job_count"]:
                raise RuntimeError("Parallel runner lost planned job receipts")
            errors=[r for r in reports if r["status"]!="passed"]
            result={
                "schema":"drift-bgd-parallel-dispatch-results-v1",
                "plan_sha256":spec["plan_sha256"],
                "source_fingerprint":spec["source_fingerprint"],
                "eval_split":eval_split,"job_count":spec["job_count"],
                "passed_count":len(reports)-len(errors),
                "not_passed_count":len(errors),
                "jobs":reports,
                "complete":not errors,
                "finished_at":_utc(),
            }
            (out/"dispatch_results.json").write_text(
                json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
        if errors:
            raise RuntimeError(
                f"Parallel run incomplete ({len(errors)} failed/unstarted); "
                f"see {out/'dispatch_results.json'}")
        return result
