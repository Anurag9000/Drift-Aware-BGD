#!/usr/bin/env python3
"""Resume the frozen 360-attempt Track A roster without replacing old state."""
import collections, hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/research_recovery"
BALANCED = BASE / "track_a_balanced_original_bgd_plan_20261124.jsonl"
BALANCED_EVENTS = BASE / "track_a_balanced_original_bgd_scheduler_20261124.jsonl"
FIXED = BASE / "track_a_fixed_hold_original_bgd_plan_20261124.jsonl"
FIXED_EVENTS = BASE / "track_a_fixed_hold_original_bgd_scheduler_20261124.jsonl"
V3 = BASE / "track_a_vram_process_initialized_queue_plan_20261124_v3.jsonl"
V3_EVENTS = BASE / "track_a_vram_process_initialized_queue_scheduler_20261124_v3.jsonl"
ORIGINALS = [
    BALANCED,
    BASE / "track_a_balanced_rate_severity_remaining_plan_20261124.jsonl",
    FIXED,
    BASE / "track_a_ramp_switch_original_bgd_plan_20261124.jsonl",
    BASE / "track_a_recurrence_transient_original_bgd_plan_20261124.jsonl",
]
TASKS = BASE / "track_a_resume_queue_plan_20261126_v1.jsonl"
MANIFEST = BASE / "track_a_resume_queue_manifest_20261126_v1.json"
EVENTS = BASE / "track_a_resume_queue_scheduler_20261126_v1.jsonl"
LOGDIR = BASE / "track_a_resume_queue_logs_20261126_v1"
PER_JOB_MIB, RESERVE_MIB = 1000, 500
INIT_MIN_MIB, INIT_TIMEOUT, INIT_POLL, POLL = 700, 600, 5, 2

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def finished_indices(p):
    rows = read_rows(p)
    launched = {r["index"] for r in rows if r.get("action") == "launch"}
    finished = {r["index"] for r in rows if r.get("action") == "finish"}
    return launched, finished

def vram_free():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        universal_newlines=True).strip().splitlines()
    if len(out) != 1:
        raise RuntimeError("Expected one physical GPU")
    return int(out[0])

def process_vram(pid):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        universal_newlines=True).strip().splitlines()
    for line in out:
        cols = [x.strip() for x in line.split(",", 1)]
        if len(cols) == 2 and cols[0].isdigit() and int(cols[0]) == pid:
            return int(cols[1])
    return 0

def event(**fields):
    row = {"utc": datetime.now(timezone.utc).isoformat(), "time": time.time(), **fields}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

def classify(log):
    s = Path(log).read_text(errors="replace").lower() if Path(log).exists() else ""
    if any(x in s for x in ("out of memory", "cublas_status_alloc_failed", "cublas_status_not_initialized")):
        return "resource_failure"
    if any(x in s for x in ("floatingpointerror", "non-finite predictive surprise", "invalid bgd posterior")):
        return "scientific_numerical_failure"
    return "other_failure"

def make_plan():
    if TASKS.exists() or MANIFEST.exists():
        raise SystemExit("Resume plan already exists; refusing to replace it")
    original = {}
    for p in ORIGINALS:
        for i, row in enumerate(read_rows(p)):
            original[row["config"]["output_dir"]] = (str(p.relative_to(ROOT)), i, row)
    if len(original) != 335:
        raise SystemExit("Expected 335 unique original Track A jobs")
    v3rows = read_rows(V3)
    if len(v3rows) != 296:
        raise SystemExit("Expected 296 frozen queue rows")
    v3outs = {r["config"]["output_dir"] for r in v3rows}
    if len(v3outs & set(original)) != 271 or len(v3outs - set(original)) != 25:
        raise SystemExit("Frozen queue must contain 271 originals and 25 planned retries")
    launched, done = finished_indices(V3_EVENTS)
    fl, fd = finished_indices(FIXED_EVENTS)
    bl, bd = finished_indices(BALANCED_EVENTS)
    todo = [(str(V3.relative_to(ROOT)), i, v3rows[i]) for i in range(len(v3rows)) if i not in done]
    todo += [(str(FIXED.relative_to(ROOT)), i, read_rows(FIXED)[i]) for i in sorted(fl - fd)]
    todo += [(str(BALANCED.relative_to(ROOT)), i, read_rows(BALANCED)[i]) for i in sorted(bl - bd)]
    seen, pending = set(), []
    for source, index, row in todo:
        cfg = row["config"]
        out = ROOT / cfg["output_dir"]
        if cfg["output_dir"] in seen:
            raise SystemExit("Duplicate output in resume roster: " + cfg["output_dir"])
        seen.add(cfg["output_dir"])
        summary, ckpt, manifest = out / "summary.json", out / "training_checkpoint.pt", out / "manifest.json"
        if summary.exists():
            raise SystemExit("Unexpected summary in unfinished roster: " + str(out))
        partial = ckpt.exists() or manifest.exists()
        if partial and not (ckpt.is_file() and manifest.is_file()):
            raise SystemExit("Partial run lacks checkpoint/manifest pair: " + str(out))
        pending.append({"source_plan": source, "source_index": index,
                        "job_id": row["job_id"], "output_dir": cfg["output_dir"],
                        "initial_state": "resume_checkpoint" if partial else "fresh"})
    pending.sort(key=lambda x: (x["initial_state"] != "resume_checkpoint", x["source_plan"], x["source_index"]))
    if len(pending) != 270 or sum(x["initial_state"] == "resume_checkpoint" for x in pending) != 31:
        raise SystemExit("Expected 270 remaining attempts: 31 checkpoint resumes + 239 fresh")
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in set(ORIGINALS + [V3, BALANCED_EVENTS, FIXED_EVENTS, V3_EVENTS])}
    with open(TASKS, "x", encoding="utf-8") as f:
        for row in pending:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(), "tasks": len(pending),
            "resume_checkpoint_count": 31, "fresh_count": 239,
            "terminal_attempts_before_resume": 90, "planned_total": 360,
            "original_plan_rows": 335, "planned_resource_retry_rows": 25,
            "source_hashes": source_hashes, "task_plan_sha256": sha(TASKS)}
    with open(MANIFEST, "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True); f.write("\n")
        f.flush(); os.fsync(f.fileno())
    print(json.dumps(meta, indent=2))

def run():
    meta = json.loads(MANIFEST.read_text())
    if sha(TASKS) != meta["task_plan_sha256"]:
        raise SystemExit("Resume plan hash mismatch")
    for p, digest in meta["source_hashes"].items():
        if sha(ROOT / p) != digest:
            raise SystemExit("Frozen source/ledger hash mismatch: " + p)
    tasks = read_rows(TASKS)
    if EVENTS.exists():
        raise SystemExit("Resume scheduler already has an event log; inspect before restart")
    LOGDIR.mkdir(parents=True, exist_ok=False)
    queue = collections.deque(range(len(tasks)))
    running, halted = {}, None
    event(action="start", planned=len(tasks), resumed=meta["resume_checkpoint_count"],
          fresh=meta["fresh_count"], free_mib=vram_free(), per_job_mib=PER_JOB_MIB,
          reserve_mib=RESERVE_MIB, policy="admit while measured VRAM permits")
    while queue or running:
        for pid, (proc, ti, log) in list(running.items()):
            rc = proc.poll()
            if rc is None: continue
            del running[pid]
            kind = "success" if rc == 0 else classify(log)
            event(action="finish", task=ti, source_plan=tasks[ti]["source_plan"],
                  source_index=tasks[ti]["source_index"], pid=pid, returncode=rc,
                  classification=kind, free_mib=vram_free(), log=str(log.relative_to(ROOT)))
            if kind in ("resource_failure", "other_failure"):
                halted = kind
        if halted is None:
            while queue:
                free = vram_free()
                if free < PER_JOB_MIB + RESERVE_MIB: break
                ti = queue.popleft(); task = tasks[ti]
                log = LOGDIR / ("task_" + str(ti).zfill(4) + ".log")
                cmd = [str(ROOT / ".venv/bin/python"), "-u", "-m", "drift_aware_bgd",
                       "run-plan", "--plan-path", task["source_plan"],
                       "--job-index", str(task["source_index"]), "--data-root", "data",
                       "--no-download", "--eval-split", "validation"]
                env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = "0"
                with open(log, "x", encoding="utf-8") as f:
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                running[proc.pid] = (proc, ti, log)
                event(action="launch", task=ti, source_plan=task["source_plan"],
                      source_index=task["source_index"], output_dir=task["output_dir"],
                      initial_state=task["initial_state"], pid=proc.pid,
                      free_before_mib=free, log=str(log.relative_to(ROOT)))
                deadline = time.monotonic() + INIT_TIMEOUT
                initialized = False
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        del running[proc.pid]
                        kind = "success" if rc == 0 else classify(log)
                        event(action="finish", task=ti, source_plan=task["source_plan"],
                              source_index=task["source_index"], pid=proc.pid, returncode=rc,
                              classification=kind, free_mib=vram_free(), log=str(log.relative_to(ROOT)))
                        if kind in ("resource_failure", "other_failure"): halted = kind
                        initialized = True; break
                    used = process_vram(proc.pid)
                    if used >= INIT_MIN_MIB:
                        event(action="process_vram_initialized", task=ti, pid=proc.pid,
                              process_vram_mib=used, free_mib=vram_free())
                        initialized = True; break
                    time.sleep(INIT_POLL)
                if not initialized:
                    halted = "initialization_timeout"
                    event(action="initialization_timeout", task=ti, pid=proc.pid,
                          process_vram_mib=process_vram(proc.pid), free_mib=vram_free())
                    break
                if halted is not None: break
        if running:
            time.sleep(POLL)
        elif queue and halted is None:
            time.sleep(POLL)
    event(action="terminal", finished=sum(1 for r in read_rows(EVENTS) if r.get("action") == "finish"),
          queue_left=len(queue), halt_reason=halted, free_mib=vram_free())
    print(json.dumps({"finished": 270-len(queue), "queue_left": len(queue),
                      "halt_reason": halted, "free_mib": vram_free()}, indent=2))

def status():
    if not EVENTS.exists():
        print(json.dumps({"planned": len(read_rows(TASKS)), "status": "not_started"}, indent=2)); return
    rs = read_rows(EVENTS)
    c = collections.Counter(r.get("action") for r in rs)
    latest = rs[-1]
    print(json.dumps({"events": dict(c), "latest": latest,
                      "live_pids": [r.get("pid") for r in rs if r.get("action") == "launch" and
                                    r.get("pid") not in {x.get("pid") for x in rs if x.get("action") == "finish"}]}, indent=2))

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("plan", "run", "status"):
        raise SystemExit("usage: resume_track_a_attempt_queue_20261126.py plan|run|status")
    {"plan": make_plan, "run": run, "status": status}[sys.argv[1]]()
