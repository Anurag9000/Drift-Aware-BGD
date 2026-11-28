#!/usr/bin/env python3
"""Append low-frequency progress snapshots for the 335-job Track A cohort."""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "scripts/research_recovery/status_track_a_seed_expansion_20261127.py"
PYTHON = ROOT / ".venv/bin/python"
LOG = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_monitor.jsonl"

def append(value):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True) + "\n")
        f.flush()

def main():
    append({"event": "monitor_start", "time": time.time(), "interval_seconds": 600})
    while True:
        try:
            raw = subprocess.check_output([str(PYTHON), str(STATUS)], cwd=ROOT,
                                          universal_newlines=True, stderr=subprocess.STDOUT)
            snapshot = json.loads(raw)
            snapshot["event"] = "progress_snapshot"
            snapshot["monitor_time"] = time.time()
            append(snapshot)
            if snapshot.get("terminal_event") is not None:
                append({"event": "monitor_terminal", "time": time.time(),
                        "terminal_event": snapshot["terminal_event"]})
                return
        except Exception as exc:
            append({"event": "monitor_error", "time": time.time(), "error": repr(exc)})
        time.sleep(600)

if __name__ == "__main__":
    main()
