#!/usr/bin/env python3
"""Continue the frozen Track A roster while applying one-thread CPU pools to new jobs.

Existing run-plan processes are adopted by PID and left untouched. The old queue
dispatcher must be stopped before this manager starts so only one process admits jobs.
"""
import argparse
import collections
import json
import hashlib
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/research_recovery"
TASKS = BASE / "track_a_resume_queue_plan_20261126_v1.jsonl"
MANIFEST = BASE / "track_a_resume_queue_manifest_20261126_v1.json"
OLD_EVENTS = BASE / "track_a_resume_queue_scheduler_20261126_v1.jsonl"
OLD_LOGDIR = BASE / "track_a_resume_queue_logs_20261126_v1"
EVENTS = BASE / "track_a_threadcap_handoff_scheduler_20261126_v1.jsonl"
LOGDIR = BASE / "track_a_threadcap_handoff_logs_20261126_v1"
CAPDIR = ROOT / "scripts/research_recovery/threadcap_runtime_20261126_v1"
PER_JOB_MIB, RESERVE_MIB = 1000, 500
INIT_MIN_MIB, INIT_TIMEOUT, INIT_POLL, POLL = 700, 600, 5, 2

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def append(**fields):
    record = {"utc": datetime.now(timezone.utc).isoformat(), "time": time.time()}
    record.update(fields)
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

def free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        universal_newlines=True).strip().splitlines()
    if len(out) != 1:
        raise RuntimeError("Expected one physical GPU")
    return int(out[0])

def proc_vram(pid):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        universal_newlines=True).strip().splitlines()
    for line in out:
        col = [x.strip() for x in line.split(",", 1)]
        if len(col) == 2 and col[0].isdigit() and int(col[0]) == pid:
            return int(col[1])
    return 0

def classify(log):
    s = Path(log).read_text(errors="replace").lower() if Path(log).exists() else ""
    if any(x in s for x in ("out of memory", "cublas_status_alloc_failed", "cublas_status_not_initialized")):
        return "resource_failure"
    if any(x in s for x in ("floatingpointerror", "non-finite predictive surprise", "invalid bgd posterior")):
        return "scientific_numerical_failure"
    return "other_failure"

def argv_for(pid):
    try:
        return Path("/proc/%d/cmdline" % pid).read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return []

def matches(pid, task):
    a = argv_for(pid)
    try:
        return (a[a.index("--plan-path")+1] == task["source_plan"] and
                a[a.index("--job-index")+1] == str(task["source_index"]) and
                "run-plan" in a)
    except (ValueError, IndexError):
        return False

def dispatcher_stopped(pid):
    try:
        cmd = Path("/proc/%d/cmdline" % pid).read_bytes().decode(errors="replace")
        status = Path("/proc/%d/status" % pid).read_text()
    except OSError:
        return False
    state = [x for x in status.splitlines() if x.startswith("State:")]
    return ("resume_track_a_attempt_queue_20261126.py" in cmd and state and
            state[0].split()[1] in ("T", "t"))

def inventory():
    meta = json.loads(MANIFEST.read_text())
    tasks = rows(TASKS)
    if sha(TASKS) != meta["task_plan_sha256"]:
        raise RuntimeError("Frozen task plan hash mismatch")
    for name, digest in meta["source_hashes"].items():
        if sha(ROOT / name) != digest:
            raise RuntimeError("Frozen source or ledger hash mismatch: " + name)
    old = rows(OLD_EVENTS)
    launches = {r["pid"]: r for r in old if r.get("action") == "launch"}
    finishes = {r["pid"]: r for r in old if r.get("action") == "finish"}
    succeeded = set()
    failed = [r for r in finishes.values() if r.get("returncode") != 0]
    if failed:
        raise RuntimeError("Old scheduler contains failed attempts; resolve before handoff")
    active = {}
    launched_tasks = set()
    for pid, record in launches.items():
        ti = record["task"]
        if ti < 0 or ti >= len(tasks) or ti in launched_tasks:
            raise RuntimeError("Invalid or duplicate task index in old ledger: %s" % ti)
        launched_tasks.add(ti)
        summary = ROOT / tasks[ti]["output_dir"] / "summary.json"
        if pid in finishes:
            if finishes[pid].get("returncode") != 0 or not summary.is_file():
                raise RuntimeError("Prior successful finish lacks summary: task %s" % ti)
            succeeded.add(ti)
        elif matches(pid, tasks[ti]):
            active[pid] = {"task": ti, "old_log": str(ROOT / record["log"])}
        elif summary.is_file():
            # A worker can exit successfully just before the old dispatcher records finish.
            succeeded.add(ti)
        else:
            raise RuntimeError("Unfinished worker is neither live nor summarized: PID %s" % pid)
    source_plans = {r["source_plan"] for r in tasks}
    observed = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        a = argv_for(pid)
        if "run-plan" not in a:
            continue
        try:
            plan_arg = a[a.index("--plan-path") + 1]
        except (ValueError, IndexError):
            continue
        if plan_arg in source_plans:
            observed.add(pid)
    if observed != set(active):
        raise RuntimeError("Run-plan PID inventory differs from frozen scheduler ledger: ledger=%s observed=%s" % (sorted(active), sorted(observed)))
    if len(tasks) != 270 or len(succeeded) + len(active) + (len(tasks) - len(launched_tasks)) != len(tasks):
        raise RuntimeError("Unexpected frozen-roster state")
    todo = [i for i in range(len(tasks)) if i not in succeeded and
            i not in {r["task"] for r in active.values()}]
    return meta, tasks, old, succeeded, active, todo

def runtime_env():
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(CAPDIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        "OMP_NUM_THREADS": "1",
        "OMP_THREAD_LIMIT": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "BGD_THREADCAP_RUNTIME": "one_thread_intra_inter_20261126_v1",
    })
    return env

def run(args):
    meta, tasks, old, succeeded, active, todo = inventory()
    if not dispatcher_stopped(args.dispatcher_pid):
        raise RuntimeError("Old dispatcher PID %d is not confirmed stopped; refusing concurrent queue control" %
                           args.dispatcher_pid)
    if EVENTS.exists() or LOGDIR.exists():
        raise RuntimeError("Handoff artifacts already exist; inspect before restart")
    LOGDIR.mkdir(parents=True, exist_ok=False)
    # Exclusive ledger creation prevents a second manager from taking control.
    fd = os.open(str(EVENTS), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd)
    append(action="handoff_start", old_dispatcher_pid=args.dispatcher_pid,
           adopted_workers=len(active), already_successful=len(succeeded),
           waiting=len(todo), free_mib=free_mib(), per_job_mib=PER_JOB_MIB,
           reserve_mib=RESERVE_MIB, thread_runtime="OMP/MKL/OpenBLAS/NumExpr=1; PyTorch intra/inter-op=1",
           source_task_plan_sha256=meta["task_plan_sha256"])
    running = {}
    for pid, item in active.items():
        running[pid] = {"task": item["task"], "proc": None, "log": item["old_log"], "adopted": True}
        append(action="adopt", task=item["task"], pid=pid, log=item["old_log"])
    queue = collections.deque(todo)
    halted = None
    env = runtime_env()
    while queue or running:
        for pid, item in list(running.items()):
            proc = item["proc"]
            if proc is not None:
                rc = proc.poll()
                alive = rc is None
            else:
                alive = matches(pid, tasks[item["task"]])
                rc = None
            if alive:
                continue
            del running[pid]
            task = tasks[item["task"]]
            summary = ROOT / task["output_dir"] / "summary.json"
            if rc == 0 or (proc is None and summary.is_file()):
                kind = "success"
            elif rc is not None and rc != 0:
                kind = classify(item["log"])
            else:
                kind = classify(item["log"])
            append(action="finish", task=item["task"], source_plan=task["source_plan"],
                   source_index=task["source_index"], pid=pid, returncode=rc,
                   adopted=item["adopted"], classification=kind,
                   summary_exists=summary.is_file(), free_mib=free_mib(), log=item["log"])
            if kind != "success":
                halted = kind
        if halted is None:
            while queue:
                free = free_mib()
                if free < PER_JOB_MIB + RESERVE_MIB:
                    break
                ti = queue.popleft()
                task = tasks[ti]
                log = LOGDIR / ("task_%04d.log" % ti)
                cmd = [str(ROOT / ".venv/bin/python"), "-u", "-m", "drift_aware_bgd",
                       "run-plan", "--plan-path", task["source_plan"],
                       "--job-index", str(task["source_index"]), "--data-root", "data",
                       "--no-download", "--eval-split", "validation"]
                with log.open("x", encoding="utf-8") as f:
                    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                            stdout=f, stderr=subprocess.STDOUT)
                running[proc.pid] = {"task": ti, "proc": proc, "log": str(log), "adopted": False}
                append(action="launch", task=ti, source_plan=task["source_plan"],
                       source_index=task["source_index"], output_dir=task["output_dir"],
                       initial_state=task["initial_state"], pid=proc.pid,
                       free_before_mib=free, log=str(log.relative_to(ROOT)),
                       thread_runtime="one_thread_intra_inter_20261126_v1")
                deadline = time.monotonic() + INIT_TIMEOUT
                initialized = False
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        del running[proc.pid]
                        summary = ROOT / task["output_dir"] / "summary.json"
                        kind = "success" if rc == 0 else classify(log)
                        append(action="finish", task=ti, source_plan=task["source_plan"],
                               source_index=task["source_index"], pid=proc.pid, returncode=rc,
                               adopted=False, classification=kind, summary_exists=summary.is_file(),
                               free_mib=free_mib(), log=str(log.relative_to(ROOT)))
                        if kind != "success":
                            halted = kind
                        initialized = True
                        break
                    used = proc_vram(proc.pid)
                    if used >= INIT_MIN_MIB:
                        append(action="process_vram_initialized", task=ti, pid=proc.pid,
                               process_vram_mib=used, free_mib=free_mib())
                        initialized = True
                        break
                    time.sleep(INIT_POLL)
                if not initialized:
                    halted = "initialization_timeout"
                    append(action="initialization_timeout", task=ti, pid=proc.pid,
                           process_vram_mib=proc_vram(proc.pid), free_mib=free_mib())
                    break
                if halted:
                    break
        if running:
            time.sleep(POLL)
        elif queue and halted is None:
            time.sleep(POLL)
    append(action="terminal", successful_finishes=sum(
        1 for r in rows(EVENTS) if r.get("action") == "finish" and r.get("classification") == "success"),
        queue_left=len(queue), halt_reason=halted, free_mib=free_mib())
    print(json.dumps({"queue_left": len(queue), "halt_reason": halted,
                      "free_mib": free_mib()}, indent=2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("audit", "run"))
    ap.add_argument("--dispatcher-pid", type=int, default=6123)
    args = ap.parse_args()
    meta, tasks, old, succeeded, active, todo = inventory()
    report = {"status": "ready" if dispatcher_stopped(args.dispatcher_pid) else "old_dispatcher_running",
              "tasks": len(tasks), "successful_before_handoff": len(succeeded),
              "adopted_workers": len(active), "waiting_after_adoption": len(todo),
              "free_mib": free_mib(), "thread_cap": "1 intra-op / 1 inter-op plus OMP/MKL/OpenBLAS/NumExpr=1",
              "old_event_count": len(old), "plan_sha256": meta["task_plan_sha256"]}
    if args.mode == "audit":
        print(json.dumps(report, indent=2))
        return
    run(args)

if __name__ == "__main__":
    main()
