#!/usr/bin/env python3
"""Wait for successful terminal state of the frozen 335-job Track A cohort."""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_events.jsonl"
LOG = ROOT / "results/research_recovery/track_a_supplemental_seed_expansion_20261127_analysis_watcher.log"
ANALYZER = ROOT / "scripts/research_recovery/analyze_track_a_seed_expansion_20261127.py"

def record(value):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True) + "\n")
        f.flush()

def main():
    record({"event": "watcher_start", "time": time.time(), "expected_jobs": 335})
    while True:
        try:
            rows = [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            record({"event": "ledger_read_error", "time": time.time(), "error": str(exc)})
            time.sleep(60)
            continue
        terminal = next((row for row in reversed(rows) if row.get("action") == "terminal"), None)
        if terminal is None:
            time.sleep(60)
            continue
        if (terminal.get("finished") != 335 or terminal.get("queue_left") != 0
                or terminal.get("halt_reason") is not None):
            record({"event": "handoff_required", "time": time.time(), "terminal": terminal})
            return
        result = subprocess.run(
            [str(ROOT / ".venv/bin/python"), str(ANALYZER)],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        record({"event": "analysis_finished" if result.returncode == 0 else "analysis_failed",
                "time": time.time(), "returncode": result.returncode, "output": result.stdout})
        return

if __name__ == "__main__":
    main()
