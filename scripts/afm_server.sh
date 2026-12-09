#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/afm/main.json}"
stage="${2:-doctor}"
shift "$(( $# > 0 ? 1 : 0 ))"
if (( $# > 0 )); then shift; fi
# All path overrides are forwarded; use a fresh run ID after code/config changes.
python -m fluxgapfill.experiments "$stage" --config "$config" "$@"
