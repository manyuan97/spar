#!/usr/bin/env bash
# Launch dual-arm 14-DoF RoboDojo evaluation (https://arxiv.org/abs/2607.04434).
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b RUN_MODE=live ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
RUN_MODE="${RUN_MODE:-replay}"   # live (requires Isaac Sim + ROBODOJO_ROOT) | replay
MODE="${MODE:-fast}"             # fast | think
TEMPERATURE="${TEMPERATURE:-0.0}"
OUT_JSON="${OUT_JSON:-./eval_outputs/robodojo.json}"

EXTRA_ARGS=()
[ -n "${ROBODOJO_ROOT:-}" ] && EXTRA_ARGS+=(--robodojo-root "${ROBODOJO_ROOT}")
[ -n "${EPISODES_JSON:-}" ] && EXTRA_ARGS+=(--episodes-json "${EPISODES_JSON}")
[ -n "${EPISODES_DIR:-}" ] && EXTRA_ARGS+=(--episodes-dir "${EPISODES_DIR}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_robodojo.py" \
  --run-mode "${RUN_MODE}" \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --temperature "${TEMPERATURE}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
