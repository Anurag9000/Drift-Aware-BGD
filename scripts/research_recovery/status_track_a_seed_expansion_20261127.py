#!/usr/bin/env python3
"""Read-only status report for the supplemental Track A seed expansion."""
import argparse
import json
import subprocess
import statistics
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127.jsonl"
EVENTS = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_events.jsonl"


def read_jsonl(path):
    result = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                if line.strip():
                    result.append(json.loads(line))
            except json.JSONDecodeError:
                # A live writer may be partway through its final JSON record.
                continue
    return result


def trace_progress(path):
    try:
        steps = 0
        last_step = None
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                steps += 1
                last_step = item.get("step")
        return {"rows": steps, "last_step": last_step}
    except OSError:
        return {"rows": 0, "last_step": None}


def gpu_status():
    try:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
        rows = []
        for line in output.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 4:
                rows.append({"name": parts[0], "total_mib": int(parts[1]),
                             "used_mib": int(parts[2]), "free_mib": int(parts[3])})
        return rows
    except Exception as exc:
        return {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="emit JSON (the default format)")
    parser.add_argument("--details", action="store_true", help="include one row per active job")
    args = parser.parse_args()
    jobs = [json.loads(x) for x in PLAN.read_text().splitlines() if x.strip()]
    events = read_jsonl(EVENTS)
    launches = {int(e["index"]): e for e in events if e.get("action") == "launch"}
    finishes = {int(e["index"]): e for e in events if e.get("action") == "finish"}
    terminal = next((e for e in reversed(events) if e.get("action") == "terminal"), None)
    active = sorted(set(launches) - set(finishes))
    classes = Counter(e.get("classification", "unknown") for e in finishes.values())
    active_rows = []
    for i in active:
        cfg = jobs[i]["config"]
        out = ROOT / cfg["output_dir"]
        progress = trace_progress(out / "prequential.jsonl")
        checkpoint = out / "training_checkpoint.pt"
        active_rows.append({
            "index": i, "seed": cfg["seed"], "pid": launches[i].get("pid"),
            "output_dir": cfg["output_dir"], **progress,
            "checkpoint_exists": checkpoint.is_file(),
            "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else 0,
        })
    steps = [r["last_step"] for r in active_rows if isinstance(r.get("last_step"), int)]
    checkpoints = sum(bool(r["checkpoint_exists"]) for r in active_rows)
    report = {
        "observed_local_epoch": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "plan_jobs": len(jobs), "launched": len(launches),
        "finished": len(finishes), "successful_exit": classes.get("success", 0),
        "failed_exit": sum(v for k, v in classes.items() if k != "success"),
        "finish_classifications": dict(sorted(classes.items())),
        "active": len(active), "unlaunched": len(jobs) - len(launches),
        "terminal_event": terminal,
        "active_progress_summary": {
            "min_last_step": min(steps) if steps else None,
            "median_last_step": statistics.median(steps) if steps else None,
            "max_last_step": max(steps) if steps else None,
            "active_with_checkpoint": checkpoints,
            "active_without_checkpoint": len(active_rows) - checkpoints,
        },
        "gpu": gpu_status(),
    }
    if args.details:
        report["active_job_progress"] = active_rows
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
