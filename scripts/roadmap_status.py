"""Report implementation backlog without confusing code with scientific evidence."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROADMAP = Path(__file__).resolve().parents[1]/"research"/"implementation_tasks.json"
ALLOWED = {"needs_audit", "coded_unverified", "full_checkout_verified",
           "reference_parity_verified", "hardware_verified", "not_applicable"}


def load_roadmap(path: Path = ROADMAP):
    data = json.loads(path.read_text())
    tasks = data["tasks"]
    if len(tasks) != 181 or [x["id"] for x in tasks] != list(range(1,182)):
        raise ValueError("Research roadmap must retain all 181 numbered steps")
    if len(data["phases"]) != 15 or any(t["status"] not in ALLOWED for t in tasks):
        raise ValueError("Unknown research phase or implementation status")
    for item in tasks:
        if item["status"] != "needs_audit" and item["status"] != "not_applicable":
            if not isinstance(item.get("commit"),str) or len(item["commit"])!=40:
                raise ValueError(f"Implementation evidence missing for step {item['id']}")
    return data


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",type=int)
    parser.add_argument("--status",choices=sorted(ALLOWED))
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args(argv)
    info=load_roadmap()
    matching=[t for t in info["tasks"]
              if (args.phase is None or t["phase"]==args.phase)
              and (args.status is None or t["status"]==args.status)]
    if args.json:
        print(json.dumps({"tasks":matching,"counts":dict(Counter(
            t["status"] for t in matching))},indent=2))
    else:
        for t in matching:
            print(f"{t['id']:3}  P{t['phase']:02}  {t['status']:19} {t['title']}")
        print(f"Total: {len(matching)}")


if __name__=="__main__":
    main()
