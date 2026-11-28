#!/usr/bin/env python3
"""Single VRAM-only dispatcher for queued Track A jobs and allocation retries."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
PLAN = ROOT / "results/research_recovery/track_a_vram_process_initialized_queue_plan_20261124_v3.jsonl"
MANIFEST = ROOT / "results/research_recovery/track_a_vram_process_initialized_queue_manifest_20261124_v3.json"
EVENTS = ROOT / "results/research_recovery/track_a_vram_process_initialized_queue_scheduler_20261124_v3.jsonl"
LOGDIR = ROOT / "results/research_recovery/track_a_vram_process_initialized_queue_v3_logs"
PER_JOB_MIB = 1000
RESERVE_MIB = 500
INIT_MIN_PROCESS_MIB = 700
INIT_TIMEOUT_SECONDS = 600
INIT_POLL_SECONDS = 5
POLL_SECONDS = 2

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def free_mib() -> int:
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError("expected exactly one physical CUDA GPU")
    return int(lines[0])

def process_vram_mib(pid: int) -> int:
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory",
         "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()
    for line in lines:
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) == 2 and int(parts[0]) == pid:
            return int(parts[1])
    return 0

def event(**fields) -> None:
    record = {"time": time.time(), "utc": datetime.now(timezone.utc).isoformat(), **fields}
    with EVENTS.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

def classify(log: Path) -> str:
    body = log.read_text(errors="replace").lower() if log.exists() else ""
    if ("out of memory" in body or "cublas_status_alloc_failed" in body
            or "cublas_status_not_initialized" in body):
        return "resource_failure"
    if ("floatingpointerror" in body or "non-finite predictive surprise" in body
            or "invalid bgd posterior" in body):
        return "scientific_numerical_failure"
    return "other_failure"

def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    if sha(PLAN) != manifest["plan_sha256"]:
        raise SystemExit("frozen queue plan hash mismatch")
    if sha(SCRIPT) != manifest["scheduler_script_sha256"]:
        raise SystemExit("frozen dispatcher script hash mismatch")
    if EVENTS.exists():
        raise SystemExit("refusing existing dispatcher event log")
    LOGDIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in PLAN.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["jobs"]:
        raise SystemExit("plan row count does not match dispatcher manifest")

    queue = list(range(len(rows)))
    running: dict[int, tuple[subprocess.Popen, int, Path]] = {}
    scientific_failures = []
    halt_reason = None
    event(action="start", total_jobs=len(queue), free_mib=free_mib(),
          per_job_estimate_mib=PER_JOB_MIB, reserved_headroom_mib=RESERVE_MIB,
          admission="single dispatcher; live VRAM only; no concurrent queue admission")

    while queue or running:
        for pid, (process, index, log) in list(running.items()):
            rc = process.poll()
            if rc is None:
                continue
            del running[pid]
            kind = "success" if rc == 0 else classify(log)
            event(action="finish", index=index, pid=pid, returncode=rc,
                  classification=kind, free_mib=free_mib(),
                  log=str(log.relative_to(ROOT)))
            if kind == "scientific_numerical_failure":
                scientific_failures.append(index)
            elif kind in ("resource_failure", "other_failure"):
                halt_reason = kind

        launched = False
        while queue and halt_reason is None:
            # Reap every process before each admission; a fast OOM must not
            # release VRAM and accidentally look like spare launch capacity.
            for old_pid, (old_process, old_index, old_log) in list(running.items()):
                old_rc = old_process.poll()
                if old_rc is None:
                    continue
                del running[old_pid]
                old_kind = "success" if old_rc == 0 else classify(old_log)
                event(action="finish", index=old_index, pid=old_pid,
                      returncode=old_rc, classification=old_kind,
                      free_mib=free_mib(), log=str(old_log.relative_to(ROOT)))
                if old_kind == "scientific_numerical_failure":
                    scientific_failures.append(old_index)
                elif old_kind in ("resource_failure", "other_failure"):
                    halt_reason = old_kind
            if halt_reason is not None:
                break
            available = free_mib()
            if available < PER_JOB_MIB + RESERVE_MIB:
                break
            index = queue.pop(0)
            log = LOGDIR / ("job_" + str(index).zfill(4) + ".log")
            if log.exists():
                raise RuntimeError("refusing existing worker log " + str(log))
            cmd = [
                str(ROOT / ".venv/bin/python"), "-u", "-m", "drift_aware_bgd",
                "run-plan", "--plan-path", str(PLAN.relative_to(ROOT)),
                "--job-index", str(index), "--data-root", "data",
                "--no-download", "--eval-split", "validation",
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "0"
            with log.open("x", encoding="utf-8") as output:
                process = subprocess.Popen(
                    cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT
                )
            running[process.pid] = (process, index, log)
            event(action="launch", index=index, pid=process.pid,
                  origin=manifest["rows"][index]["origin"],
                  free_before_mib=available, log=str(log.relative_to(ROOT)))
            init_deadline = time.monotonic() + INIT_TIMEOUT_SECONDS
            initialized = False
            while time.monotonic() < init_deadline:
                rc = process.poll()
                if rc is not None:
                    del running[process.pid]
                    kind = "success" if rc == 0 else classify(log)
                    event(action="finish", index=index, pid=process.pid,
                          returncode=rc, classification=kind, free_mib=free_mib(),
                          log=str(log.relative_to(ROOT)))
                    if kind == "scientific_numerical_failure":
                        scientific_failures.append(index)
                    elif kind in ("resource_failure", "other_failure"):
                        halt_reason = kind
                    initialized = True
                    break
                process_memory = process_vram_mib(process.pid)
                if process_memory >= INIT_MIN_PROCESS_MIB:
                    event(action="process_vram_initialized", index=index,
                          pid=process.pid, process_vram_mib=process_memory,
                          free_mib=free_mib())
                    initialized = True
                    break
                time.sleep(INIT_POLL_SECONDS)
            launched = True
            if not initialized:
                halt_reason = "initialization_timeout"
                event(action="initialization_timeout", index=index,
                      pid=process.pid, process_vram_mib=process_vram_mib(process.pid),
                      free_mib=free_mib())
                break
            if halt_reason is not None:
                break

        if running and (not launched or halt_reason is not None):
            time.sleep(POLL_SECONDS)
        elif queue and not running and halt_reason is None:
            time.sleep(POLL_SECONDS)

    prior = [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]
    terminal = {
        "action": "terminal",
        "finished": sum(1 for item in prior if item.get("action") == "finish"),
        "queue_left": len(queue),
        "scientific_numerical_failures": scientific_failures,
        "halt_reason": halt_reason,
        "free_mib": free_mib(),
    }
    terminal["nonzero_exits"] = sum(
        1 for item in prior
        if item.get("action") == "finish" and item.get("returncode") != 0
    )
    event(**terminal)
    print(json.dumps(terminal, indent=2))

if __name__ == "__main__":
    main()

