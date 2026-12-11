#!/usr/bin/env bash
# Launch closed-loop LIBERO-Plus OOD evaluation (https://github.com/sylvestf/LIBERO-plus).
# Usage:
#   LIBERO_PLUS_REPO=/path/to/LIBERO-plus MODEL_ENDPOINT=http://127.0.0.1:8000/v1 bash examples/eval/eval_libero_plus.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIBERO_REPO="${LIBERO_PLUS_REPO:-${LIBERO_REPO:-}}"
export SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
export TRIALS_PER_TASK="${TRIALS_PER_TASK:-1}"
export OUT_JSON="${OUT_JSON:-./eval_outputs/libero_plus.json}"

exec bash "${SCRIPT_DIR}/eval_libero.sh" "$@"
