#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python scripts/run_drift_followup.py --phase preflight
# Execute only the focused ledger; no automatic expansion.
python -m pytest -q tests/test_followup_safeguards.py tests/test_proposal_diffusion.py tests/test_followup_single_seed.py
python scripts/run_drift_followup.py --phase all "$@"
