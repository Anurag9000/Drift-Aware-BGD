#!/usr/bin/env python3
"""Wait for the frozen Track A queue, then run isolated fresh-path retries."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/research_recovery"
QUEUE = BASE / "track_a_resume_queue_plan_20261126_v1.jsonl"
QUEUE_MANIFEST = BASE / "track_a_resume_queue_manifest_20261126_v1.json"
PRIMARY_EVENTS = BASE / "track_a_threadcap_handoff_scheduler_20261126_v2.jsonl"
PRESERVED = BASE / "track_a_attempt1_preserved_20261127_manifest.json"
PLAN = BASE / "track_a_no_checkpoint_retry_plan_20261127_v1.jsonl"
MANIFEST = BASE / "track_a_no_checkpoint_retry_manifest_20261127_v1.json"
EVENTS = BASE / "track_a_no_checkpoint_retry_scheduler_20261127_v1.jsonl"
LOGDIR = BASE / "track_a_no_checkpoint_retry_logs_20261127_v1"
CAPDIR = ROOT / "scripts/research_recovery/threadcap_runtime_20261126_v1"
SOURCE_PLAN_NAMES = None
WAIT_SECONDS = 600
PER_JOB_MIB = 1000
RESERVE_MIB = 500
INIT_MIN_MIB = 700
INIT_TIMEOUT = 600
POLL_SECONDS = 2

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def proc_argv(pid: int):
    try:
        return Path("/proc").joinpath(str(pid), "cmdline").read_bytes().split(b"\0")
    except OSError:
        return []

def primary_supervisors():
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        args = proc_argv(int(proc.name))
        joined = b" ".join(args)
        if b"resume_track_a_threadcap_handoff_20261126_v2.py" in joined and b" run" in joined:
            found.append(int(proc.name))
    return sorted(found)

def active_primary_workers(source_names):
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        args = proc_argv(int(proc.name))
        if b"run-plan" not in args:
            continue
        try:
            plan_arg = args[args.index(b"--plan-path") + 1].decode()
        except (ValueError, IndexError, UnicodeError):
            continue
        if plan_arg in source_names:
            found.append(int(proc.name))
    return sorted(found)

def vram_free_mib():
    try:
        value = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=15).strip()
        return int(value)
    except Exception:
        return 0

def process_vram_mib(pid: int):
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], text=True, timeout=15)
    except Exception:
        return 0
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",", 1)]
        if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == pid:
            try:
                return int(fields[1])
            except ValueError:
                return 0
    return 0

def append_event(**fields):
    record = dict(utc=datetime.now(timezone.utc).isoformat(), time=time.time(), **fields)
    with EVENTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

def verify_artifacts():
    if not all(path.is_file() for path in (QUEUE, QUEUE_MANIFEST, PRESERVED, PLAN, MANIFEST)):
        raise RuntimeError("A required frozen plan or preservation artifact is missing")
    queue_meta = json.loads(QUEUE_MANIFEST.read_text())
    replay_meta = json.loads(MANIFEST.read_text())
    if sha256(QUEUE) != queue_meta["task_plan_sha256"]:
        raise RuntimeError("Frozen queue plan hash mismatch")
    if sha256(QUEUE) != replay_meta["frozen_queue_plan_sha256"]:
        raise RuntimeError("Replay lineage references a different frozen queue")
    if sha256(PRESERVED) != replay_meta["attempt1_snapshot_manifest_sha256"]:
        raise RuntimeError("Attempt-1 preservation manifest changed")
    if sha256(PLAN) != replay_meta["plan_sha256"]:
        raise RuntimeError("Fresh-path retry plan hash mismatch")
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.experiments import read_plan
    from drift_aware_bgd.provenance import source_fingerprint
    current_fingerprint = source_fingerprint()
    if current_fingerprint != replay_meta["training_code_fingerprint"]:
        raise RuntimeError("Training code fingerprint changed after retry planning")
    queue_tasks = rows(QUEUE)
    source_names = sorted({task["source_plan"] for task in queue_tasks})
    source_plans = {name: rows(ROOT / name) for name in source_names}
    retry_rows = rows(PLAN)
    lineage = replay_meta["rows"]
    jobs = read_plan(PLAN)
    if len(jobs) != len(lineage) or len(jobs) != 20:
        raise RuntimeError("Retry plan row count differs from its lineage")
    archived = json.loads(PRESERVED.read_text())
    snapshots = {item["task"]: item for item in archived["tasks"]}
    for index, (retry, link, row) in enumerate(zip(jobs, lineage, retry_rows)):
        task_id = int(link["parent_task"])
        parent_task = queue_tasks[task_id]
        source_row = source_plans[parent_task["source_plan"]][parent_task["source_index"]]
        original = RunConfig.from_dict(source_row["config"])
        if original.digest()[:16] != parent_task["job_id"]:
            raise RuntimeError("Frozen source config mismatch for task {}".format(task_id))
        if retry.digest()[:16] != row["job_id"] or retry.digest()[:16] != link["retry_job_id"]:
            raise RuntimeError("Fresh-path retry config digest mismatch")
        if retry.output_dir != link["retry_output_dir"]:
            raise RuntimeError("Retry destination differs from lineage")
        if retry.output_dir == original.output_dir:
            raise RuntimeError("Retry would overwrite its frozen output")
        if replace_output(retry, original.output_dir).digest() != original.digest():
            raise RuntimeError("A scientific config field changed for task {}".format(task_id))
        if link["parent_output_dir"] != parent_task["output_dir"]:
            raise RuntimeError("Parent output path mismatch")
        if task_id not in snapshots or snapshots[task_id]["snapshot_dir"] != link["attempt1_snapshot_dir"]:
            raise RuntimeError("Attempt-1 snapshot lineage mismatch")
        if (ROOT / retry.output_dir).exists():
            raise RuntimeError("Retry output already exists: {}".format(retry.output_dir))
    return jobs, lineage, source_names, current_fingerprint

def replace_output(config, output_dir):
    from dataclasses import replace
    return replace(config, output_dir=output_dir)

def primary_terminal():
    events = rows(PRIMARY_EVENTS)
    starts = [e for e in events if e.get("action") == "handoff_start"]
    terminals = [e for e in events if e.get("action") == "terminal"]
    queue_meta = json.loads(QUEUE_MANIFEST.read_text())
    if not starts or starts[-1].get("source_plan_sha256") != queue_meta["task_plan_sha256"]:
        return None
    if not terminals or terminals[-1].get("queue_left") != 0:
        return None
    return terminals[-1]

def wait_for_primary(source_names):
    while True:
        supervisors = primary_supervisors()
        terminal = primary_terminal()
        workers = active_primary_workers(source_names)
        if not supervisors:
            if terminal is None:
                raise RuntimeError("Primary supervisor exited without a verified terminal queue event")
            if workers:
                raise RuntimeError("Primary terminal event exists while frozen-plan workers remain: {}".format(workers))
            return terminal
        time.sleep(WAIT_SECONDS)

def completed_parent_valid(output_dir):
    path = ROOT / output_dir
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text())
        if summary.get("status") != "completed":
            return False
        from drift_aware_bgd.experiments import validate_run
        from drift_aware_bgd.provenance import source_fingerprint
        verdict = validate_run(path)
        return bool(verdict.get("valid") and verdict.get("source_code_matches_current")
                    and source_fingerprint() == verdict.get("current_source_code_fingerprint",
                                                              source_fingerprint()))
    except Exception:
        return False

def classify(log_path: Path):
    text = log_path.read_text(errors="replace").lower() if log_path.exists() else ""
    if any(token in text for token in ("out of memory", "cublas_status_alloc_failed",
                                       "cublas_status_not_initialized")):
        return "resource_failure"
    if any(token in text for token in ("floatingpointerror", "non-finite predictive surprise",
                                       "invalid bgd posterior")):
        return "scientific_numerical_failure"
    return "other_failure"

def run_replays(jobs, lineage, source_names, fingerprint):
    if EVENTS.exists() or LOGDIR.exists():
        raise RuntimeError("Retry scheduler artifacts already exist; refusing duplicate launch")
    LOGDIR.mkdir(parents=True, exist_ok=False)
    EVENTS.touch(exist_ok=False)
    pending = []
    skipped = []
    for index, (job, link) in enumerate(zip(jobs, lineage)):
        if completed_parent_valid(link["parent_output_dir"]):
            skipped.append(int(link["parent_task"]))
        else:
            pending.append(index)
    append_event(action="start", plan_sha256=sha256(PLAN),
                 frozen_queue_sha256=sha256(QUEUE),
                 training_code_fingerprint=fingerprint,
                 planned=len(jobs), skipped_existing_success=skipped,
                 waiting=len(pending), free_mib=vram_free_mib())
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0",
               PYTHONPATH=str(CAPDIR) + (os.pathsep + os.environ["PYTHONPATH"]
                                         if os.environ.get("PYTHONPATH") else ""),
               OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1",
               BGD_THREADCAP_RUNTIME="one_thread_intra_inter_20261126_v1")
    running = {}
    while pending or running:
        for pid, item in list(running.items()):
            proc = item["proc"]
            code = proc.poll()
            if code is None:
                continue
            del running[pid]
            task_id = int(lineage[item["index"]]["parent_task"])
            summary = ROOT / jobs[item["index"]].output_dir / "summary.json"
            completed = summary.is_file() and json.loads(summary.read_text()).get("status") == "completed"
            success = code == 0 and completed
            append_event(action="finish", task=task_id, retry_index=item["index"],
                         retry_job_id=jobs[item["index"]].digest()[:16],
                         retry_output_dir=jobs[item["index"]].output_dir,
                         pid=pid, returncode=code,
                         classification="success" if success else classify(item["log"]),
                         summary_exists=summary.is_file(), log=str(item["log"].relative_to(ROOT)),
                         free_mib=vram_free_mib())
        launched = False
        while pending and vram_free_mib() >= PER_JOB_MIB + RESERVE_MIB:
            index = pending.pop(0)
            job = jobs[index]
            task_id = int(lineage[index]["parent_task"])
            log_path = LOGDIR / "task_{:04d}_attempt_03.log".format(task_id)
            cmd = [str(ROOT / ".venv/bin/python"), "-u", "-m", "drift_aware_bgd",
                   "run-plan", "--plan-path", str(PLAN.relative_to(ROOT)),
                   "--job-index", str(index), "--data-root", "data", "--no-download",
                   "--eval-split", "validation"]
            with log_path.open("x", encoding="utf-8") as f:
                proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                         stdout=f, stderr=subprocess.STDOUT)
            running[proc.pid] = {"proc": proc, "index": index, "log": log_path}
            append_event(action="launch", task=task_id, retry_index=index,
                         source_plan=str(PLAN.relative_to(ROOT)), source_index=index,
                         output_dir=job.output_dir, pid=proc.pid,
                         free_before_mib=vram_free_mib(),
                         attempt=3, thread_runtime="one_thread_intra_inter_20261126_v1",
                         log=str(log_path.relative_to(ROOT)))
            deadline = time.monotonic() + INIT_TIMEOUT
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                used = process_vram_mib(proc.pid)
                if used >= INIT_MIN_MIB:
                    append_event(action="process_vram_initialized", task=task_id,
                                 retry_index=index, pid=proc.pid,
                                 process_vram_mib=used, free_mib=vram_free_mib())
                    break
                time.sleep(5)
            launched = True
            if proc.poll() is None and process_vram_mib(proc.pid) < INIT_MIN_MIB:
                append_event(action="initialization_wait_exceeded", task=task_id,
                             retry_index=index, pid=proc.pid, free_mib=vram_free_mib())
                break
        if running:
            time.sleep(POLL_SECONDS)
        elif pending and not launched:
            time.sleep(POLL_SECONDS)
    final = rows(EVENTS)
    finished = [e for e in final if e.get("action") == "finish"]
    successes = [e for e in finished if e.get("classification") == "success"]
    failures = [e for e in finished if e.get("classification") != "success"]
    append_event(action="terminal", planned=len(jobs), skipped_existing_success=skipped,
                 finished=len(finished), successful=len(successes),
                 failures=[{k: e.get(k) for k in ("task", "classification", "log")}
                           for e in failures],
                 waiting=len(pending), active=len(running), free_mib=vram_free_mib())
    print(json.dumps({"planned": len(jobs), "finished": len(finished),
                      "successful": len(successes), "failed": len(failures),
                      "skipped_existing_success": skipped,
                      "free_mib": vram_free_mib()}, indent=2))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("audit", "wait-and-run", "run-now"))
    args = parser.parse_args()
    jobs, lineage, source_names, fingerprint = verify_artifacts()
    if args.mode == "audit":
        terminal = primary_terminal()
        print(json.dumps({"retry_jobs": len(jobs), "plan_sha256": sha256(PLAN),
                          "training_code_fingerprint": fingerprint,
                          "primary_supervisors": primary_supervisors(),
                          "primary_terminal_event": terminal,
                          "active_primary_workers": active_primary_workers(source_names),
                          "retry_outputs_existing": sum((ROOT / job.output_dir).exists()
                                                        for job in jobs),
                          "mode": "not_launched"}, indent=2))
        return
    if args.mode == "wait-and-run":
        terminal = wait_for_primary(source_names)
        append_wait = {"action": "primary_terminal_observed",
                       "primary_terminal_time": terminal.get("utc"),
                       "queue_left": terminal.get("queue_left")}
        print(json.dumps(append_wait), flush=True)
    else:
        if primary_terminal() is None:
            raise RuntimeError("Refusing run-now while the frozen supervisor is not terminal")
        if primary_supervisors() or active_primary_workers(source_names):
            raise RuntimeError("Refusing run-now while frozen supervisor or workers remain")
    run_replays(jobs, lineage, source_names, fingerprint)

if __name__ == "__main__":
    main()
