#!/usr/bin/env bash
# Launch dual-arm 14-DoF RoboDojo evaluation (https://arxiv.org/abs/2607.04434).
# Defaults match the paper evaluation protocol (T=0.5, top_p=0.95, full history,
# simulator step-limit governed, 54-task unseen-layout Strat-432 split).
#
# Usage (live Isaac Sim — default Strat-432):
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
#     ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
#
# Usage (Full-2,092: all 54 tasks x all unseen layout_set=0 layouts):
#   EPISODES_JSON=spar/rl_engine/envs/robodojo/configs/all54_set0_full2092.json \
#     ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
#
# Usage (RoboDojo-2 pickup_align 328 episodes):
#   EPISODES_JSON=spar/rl_engine/envs/robodojo/configs/pickup_align_all.json \
#     ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
#
# Usage (replay smoke test without Isaac Sim):
#   RUN_MODE=replay MODEL_ENDPOINT=http://127.0.0.1:8000/v1 bash examples/eval/eval_robodojo.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
RUN_MODE="${RUN_MODE:-live}"               # live (Isaac Sim + ROBODOJO_ROOT) | replay
MODE="${MODE:-fast}"                       # fast | think
TEMPERATURE="${TEMPERATURE:-0.5}"
TOP_P="${TOP_P:-0.95}"
MAX_TURNS="${MAX_TURNS:-0}"                # 0 = simulator step_lim governed (paper protocol)
NUM_EPISODES="${NUM_EPISODES:-0}"          # 0 = all episodes in EPISODES_JSON
CONFIG_NAME="${CONFIG_NAME:-arx_x5}"
COMPACT_WINDOW="${COMPACT_WINDOW:-0}"      # 0 = full history (paper protocol); set 6 for 24 GB edge GPU
COMPACT_STRIDE="${COMPACT_STRIDE:-8}"
OUT_JSON="${OUT_JSON:-./eval_outputs/robodojo.json}"

DEFAULT_EPISODES_JSON="${REPO_ROOT}/spar/rl_engine/envs/robodojo/configs/all54_set0_432.json"
EPISODES_JSON="${EPISODES_JSON:-}"
if [ -z "${EPISODES_JSON}" ] && [ "${RUN_MODE}" = "live" ] && [ -f "${DEFAULT_EPISODES_JSON}" ]; then
  EPISODES_JSON="${DEFAULT_EPISODES_JSON}"
fi

EXTRA_ARGS=()
[ -n "${ROBODOJO_ROOT:-}" ] && EXTRA_ARGS+=(--robodojo-root "${ROBODOJO_ROOT}")
[ -n "${EPISODES_JSON}" ] && EXTRA_ARGS+=(--episodes-json "${EPISODES_JSON}")
[ -n "${EPISODES_DIR:-}" ] && EXTRA_ARGS+=(--episodes-dir "${EPISODES_DIR}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_robodojo.py" \
  --run-mode "${RUN_MODE}" \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --max-turns "${MAX_TURNS}" \
  --num-episodes "${NUM_EPISODES}" \
  --config-name "${CONFIG_NAME}" \
  --compact-window "${COMPACT_WINDOW}" \
  --compact-stride "${COMPACT_STRIDE}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
