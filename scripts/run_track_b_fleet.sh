#!/usr/bin/env bash
set -euo pipefail
# Run from the canonical checkout in a durable local tmux session.
# No secrets, no implicit downloads, no unrelated workloads terminated.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /absolute/private/fleet.json [controller-state.json]" >&2
  exit 2
fi
FLEET="$1"
STATE="${2:-results/track_b_controller/state.json}"
"$PYTHON" -m drift_aware_bgd.track_b_plan
"$PYTHON" scripts/track_b_fleet.py audit --fleet "$FLEET" --state "$STATE"
"$PYTHON" scripts/track_b_fleet.py prepare --fleet "$FLEET" --state "$STATE"
"$PYTHON" scripts/track_b_fleet.py profile --fleet "$FLEET" --state "$STATE"
rc=0
"$PYTHON" scripts/track_b_fleet.py run --fleet "$FLEET" --state "$STATE" || rc=$?
"$PYTHON" scripts/run_track_b_auxiliary.py --fleet "$FLEET" --state "$STATE" || rc=2
exit "$rc"
