#!/usr/bin/env bash
# Launch closed-loop LIBERO evaluation against an OpenAI-compatible vLLM server (or inproc).
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b bash examples/eval/eval_libero.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
MODE="${MODE:-fast}"                                         # fast | think
SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
TASK_IDS="${TASK_IDS:-all}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
MAX_TURNS="${MAX_TURNS:-35}"
TEMPERATURE="${TEMPERATURE:-0.0}"
LIBERO_REPO="${LIBERO_REPO:-}"
SIM_PYTHON="${SIM_PYTHON:-}"
MESA_DIR="${MESA_DIR:-}"
OUT_JSON="${OUT_JSON:-./eval_outputs/libero.json}"

EXTRA_ARGS=()
[ -n "${LIBERO_REPO}" ] && EXTRA_ARGS+=(--libero-repo "${LIBERO_REPO}")
[ -n "${SIM_PYTHON}" ] && EXTRA_ARGS+=(--sim-python "${SIM_PYTHON}")
[ -n "${MESA_DIR}" ] && EXTRA_ARGS+=(--mesa-dir "${MESA_DIR}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_libero.py" \
  --backend http \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --suites "${SUITES}" \
  --task-ids "${TASK_IDS}" \
  --trials-per-task "${TRIALS_PER_TASK}" \
  --max-turns "${MAX_TURNS}" \
  --temperature "${TEMPERATURE}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
