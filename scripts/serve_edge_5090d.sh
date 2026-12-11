#!/usr/bin/env bash
# Thin wrapper forwarding to examples/serving/serve_5090d.sh.
# Usage:
#   MODEL_DIR=/path/to/ckpt SERVED_NAME=spar-9b PRECISION=fp8 bash scripts/serve_edge_5090d.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -n "${MODEL_ID:-}" ] && [ -z "${MODEL_DIR:-}" ]; then
  export MODEL_DIR="${MODEL_ID}"
fi
if [ -n "${PORT:-}" ] && [ -z "${BASE_PORT:-}" ]; then
  export BASE_PORT="${PORT}"
fi

exec bash "${REPO_ROOT}/examples/serving/serve_5090d.sh" "$@"
