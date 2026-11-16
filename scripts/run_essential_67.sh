#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/essential_67.py run --device "${DEVICE:-cuda}" "$@"
