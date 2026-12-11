#!/usr/bin/env bash
# Launch closed-loop LIBERO-Pro 4-perturbation OOD evaluation (https://github.com/Zxy-MLlab/LIBERO-PRO).
# Usage:
#   LIBERO_PRO_REPO=/path/to/LIBERO-PRO MODEL_ENDPOINT=http://127.0.0.1:8000/v1 bash examples/eval/eval_libero_pro.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIBERO_REPO="${LIBERO_PRO_REPO:-${LIBERO_REPO:-}}"
export SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
export TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
export OUT_JSON="${OUT_JSON:-./eval_outputs/libero_pro.json}"

exec bash "${SCRIPT_DIR}/eval_libero.sh" "$@"
