#!/usr/bin/env bash
# Launch closed-loop CALVIN (task_D_D, 5-task sequential chains) evaluation for SPAR.
#
# Paper-aligned defaults (CoT ablation table):
#   - Split: calvin_task_D_D, 100 5-task chains (set NUM_SEQUENCES=1000 for full 1,000-chain eval)
#   - max_turns=45 per subtask, EP_LEN=360 physics steps, T=0.2, top_p=0.95
#   - Views: 200x200 static [agentview] + 84x84 gripper [wrist]
#
# Usage:
#   CALVIN_REPO=/path/to/calvin CALVIN_DATASET_PATH=/path/to/calvin/task_D_D \
#     CALVIN_EVAL_SEQUENCES=/path/to/eval_sequences.json \
#     MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
#     bash examples/eval/eval_calvin.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
CALVIN_REPO="${CALVIN_REPO:-}"
CALVIN_DATASET_PATH="${CALVIN_DATASET_PATH:-}"
CALVIN_EVAL_SEQUENCES="${CALVIN_EVAL_SEQUENCES:-}"
MODE="${MODE:-fast}"                                         # fast | think
NUM_SEQUENCES="${NUM_SEQUENCES:-100}"
MAX_TURNS="${MAX_TURNS:-45}"
MAX_PHYS_STEPS="${MAX_PHYS_STEPS:-360}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TOP_P="${TOP_P:-0.95}"
OUT_DIR="${OUT_DIR:-./eval_outputs/calvin_d_d_${NUM_SEQUENCES}seq}"

EXTRA_ARGS=()
[ -n "${CALVIN_REPO}" ] && EXTRA_ARGS+=(--calvin-repo "${CALVIN_REPO}")
[ -n "${CALVIN_DATASET_PATH}" ] && EXTRA_ARGS+=(--dataset-path "${CALVIN_DATASET_PATH}")
[ -n "${CALVIN_EVAL_SEQUENCES}" ] && EXTRA_ARGS+=(--eval-sequences "${CALVIN_EVAL_SEQUENCES}")

PYTHONPATH="${REPO_ROOT}${CALVIN_REPO:+:${CALVIN_REPO}/calvin_env}${PYTHONPATH:+:${PYTHONPATH}}" \
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_calvin.py" \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --num-sequences "${NUM_SEQUENCES}" \
  --max-turns "${MAX_TURNS}" \
  --max-phys-steps "${MAX_PHYS_STEPS}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --output-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
