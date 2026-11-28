#!/usr/bin/env python3
"""Read-only, PID-reconciled status for the 2026-11-26 Track A handoff."""
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/research_recovery"
TASKS = BASE / "track_a_resume_queue_plan_20261126_v1.jsonl"
OLD = BASE / "track_a_resume_queue_scheduler_20261126_v1.jsonl"
HANDOFF = BASE / "track_a_threadcap_handoff_scheduler_20261126_v1.jsonl"

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def read_argv(pid):
    try:
        return [x for x in Path("/proc/%d/cmdline" % pid).read_bytes().decode(
            errors="replace").split("\0") if x]
    except OSError:
        return []

def proc_state(pid):
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("State:"):
                return line.split()[1]
    except OSError:
        pass
    return "missing"

def thread_count(pid):
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None

def env_value(pid, key):
    try:
        for item in Path("/proc/%d/environ" % pid).read_bytes().split(b"\0"):
            if item.startswith(key.encode() + b"="):
                return item.split(b"=", 1)[1].decode(errors="replace")
    except OSError:
        pass
    return None

def latest_step(path):
    try:
        trace = path / "prequential.jsonl"
        with trace.open("rb") as stream:
            stream.seek(0, 2)
            end = stream.tell()
            stream.seek(max(0, end - 4096))
            return int(json.loads(stream.read().splitlines()[-1])["step"])
    except (OSError, ValueError, IndexError, KeyError):
        return None

def main():
    tasks = read_rows(TASKS)
    old = read_rows(OLD)
    handoff = read_rows(HANDOFF)
    old_launch = {r["pid"]: r for r in old if r.get("action") == "launch"}
    old_finish = {r["pid"]: r for r in old if r.get("action") == "finish"}
    handoff_track = {r["pid"]: r for r in handoff if r.get("action") in ("adopt", "launch")}
    handoff_finish = {r["pid"]: r for r in handoff if r.get("action") == "finish"}

    plan_cache = {}
    def plan_row(task_index):
        task = tasks[task_index]
        source = task["source_plan"]
        if source not in plan_cache:
            plan_cache[source] = read_rows(ROOT / source)
        return task, plan_cache[source][task["source_index"]]

    completion_cache = {}
    def has_completed_artifacts(task_index):
        if task_index in completion_cache:
            return completion_cache[task_index]
        task, plan = plan_row(task_index)
        output = ROOT / task["output_dir"]
        try:
            summary = json.loads((output / "summary.json").read_text())
            manifest = json.loads((output / "manifest.json").read_text())
            total = int(plan["config"]["stream"]["total_steps"])
            valid = (summary.get("status") == "completed"
                     and manifest.get("status") == "completed"
                     and summary.get("completed_steps") == total
                     and summary.get("total_steps") == total)
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        completion_cache[task_index] = valid
        return valid

    successful = set()
    failures = {}
    for pid, r in old_finish.items():
        if r.get("returncode") == 0 and has_completed_artifacts(r["task"]):
            successful.add(r["task"])
        else:
            failures[r["task"]] = dict(r, status_reason="no completed summary/manifest" if
                                       r.get("returncode") == 0 else "nonzero exit")
    for pid, r in handoff_finish.items():
        task = r["task"]
        if r.get("classification") == "success" and has_completed_artifacts(task):
            successful.add(task)
            failures.pop(task, None)
        else:
            failures[task] = dict(r, status_reason="success event lacks completed summary/manifest"
                                 if r.get("classification") == "success" else "scheduler failure")

    active = []
    unresolved = []
    for pid, r in handoff_track.items():
        if pid in handoff_finish:
            continue
        task_index = r["task"]
        task, plan = plan_row(task_index)
        argv = read_argv(pid)
        try:
            matched = (
                "run-plan" in argv
                and argv[argv.index("--plan-path") + 1] == task["source_plan"]
                and argv[argv.index("--job-index") + 1] == str(task["source_index"])
            )
        except (ValueError, IndexError):
            matched = False
        if not matched:
            summary = ROOT / task["output_dir"] / "summary.json"
            if summary.is_file() and has_completed_artifacts(task_index):
                successful.add(task_index)
            else:
                unresolved.append({"task": task_index, "pid": pid,
                                   "proc_state": proc_state(pid),
                                   "reason": "ledger worker is not live and has no summary"})
            continue
        output = ROOT / task["output_dir"]
        total = int(plan["config"]["stream"]["total_steps"])
        active.append({
            "task": task_index, "pid": pid, "adopted": r.get("action") == "adopt",
            "runtime_profile": r.get("thread_runtime", "legacy_uncapped_adopted"
                                     if r.get("action") == "adopt" else "unspecified"),
            "threads": thread_count(pid),
            "runtime_marker": env_value(pid, "BGD_THREADCAP_RUNTIME"),
            "step": latest_step(output), "total_steps": total,
            "summary_exists": (output / "summary.json").is_file(),
        })

    successful -= set(failures)
    active_tasks = {r["task"] for r in active}
    if len(tasks) != 270:
        raise RuntimeError("Frozen queue length changed: %d" % len(tasks))
    waiting = len(tasks) - len(successful) - len(failures) - len(active_tasks) - len(unresolved)
    handoff_counts = dict(Counter(r.get("action") for r in handoff))
    manager_pids = []
    old_dispatcher = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        argv = read_argv(pid)
        if "scripts/research_recovery/resume_track_a_threadcap_handoff_20261126_v1.py" in argv:
            manager_pids.append({"pid": pid, "state": proc_state(pid)})
        if "scripts/research_recovery/resume_track_a_attempt_queue_20261126.py" in argv:
            old_dispatcher.append({"pid": pid, "state": proc_state(pid)})
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader"
    ], universal_newlines=True).strip()
    print(json.dumps({
        "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "recovery_roster": {
            "successful": len(successful), "active_verified": len(active),
            "waiting": waiting, "failed_needing_resolution": len(failures),
            "unresolved": unresolved,
        },
        "frozen_360": {
            "prior_terminal_attempts": 90,
            "terminal_current_successes": len(successful),
            "terminal_attempts_including_prior": 90 + len(successful),
            "remaining_to_success": len(tasks) - len(successful),
        },
        "handoff_events": handoff_counts,
        "active_workers": sorted(active, key=lambda r: r["task"]),
        "manager_processes": manager_pids, "old_dispatcher_processes": old_dispatcher,
        "gpu": gpu,
    }, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
