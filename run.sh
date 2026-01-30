#!/usr/bin/env bash
set -euo pipefail

# Simple runner for Trusted SFC experiments.
# Usage:
#   ./run.sh all
#   ./run.sh validity --repeats 500
#
# By default uses configs/default.json. Override with:
#   CONFIG=configs/fast.json ./run.sh all

CMD="${1:-all}"
shift || true

CONFIG="${CONFIG:-configs/default.json}"
PY="${PYTHON:-python3}"

# Note: --config must appear before the subcommand.
"${PY}" src/trusted_sfc_experiments.py --config "${CONFIG}" "${CMD}" "$@"
