#!/usr/bin/env bash
# Thin wrapper forwarding to examples/eval/eval_libero.sh (or eval_libero_plus.sh / eval_libero_pro.sh).
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b bash scripts/eval_libero.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

case "${SUITE:-libero}" in
  libero_plus)
    exec bash "${REPO_ROOT}/examples/eval/eval_libero_plus.sh" "$@"
    ;;
  libero_pro)
    exec bash "${REPO_ROOT}/examples/eval/eval_libero_pro.sh" "$@"
    ;;
  *)
    exec bash "${REPO_ROOT}/examples/eval/eval_libero.sh" "$@"
    ;;
esac
