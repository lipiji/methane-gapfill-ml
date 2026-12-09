#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Same defaults and options as the one-command Python entry point.
python run_afm.py "$@"
