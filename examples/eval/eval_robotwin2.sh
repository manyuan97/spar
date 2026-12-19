#!/usr/bin/env bash
# Launch closed-loop RoboTwin 2.0 dual-arm evaluation (aloha-agilex, SAPIEN).
#
# Paper-aligned defaults (Tables 4, 5, CoT ablation, and README News):
#   - 10 tasks x 10 episodes = 100 episodes on `demo_clean` (optional: MODE=demo_randomized)
#   - start_seed=100000, max_turns=45, temperature=0.2, top_p=0.95, 3x 640x480 (Large_D435)
#   - mplib_screw planner, zero-CoT Fast mode by default (set REASONING_MODE=think for Think)
#
# Usage:
#   ROBOTWIN_ROOT=/path/to/RoboTwin MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
#     SERVED_NAME=spar-9b bash examples/eval/eval_robotwin2.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-}"
MODE="${MODE:-demo_clean}"                                   # demo_clean | demo_randomized
REASONING_MODE="${REASONING_MODE:-fast}"                     # fast | think
TASKS="${TASKS:-beat_block_hammer,blocks_ranking_rgb,click_bell,pick_diverse_bottles,handover_block,move_can_pot,open_laptop,pick_dual_bottles,place_empty_cup,stack_blocks_two}"
EPISODES_PER_TASK="${EPISODES_PER_TASK:-10}"
START_SEED="${START_SEED:-100000}"
MAX_TURNS="${MAX_TURNS:-45}"
TEMPERATURE="${TEMPERATURE:-0.2}"
TOP_P="${TOP_P:-0.95}"
OUT_DIR="${OUT_DIR:-./eval_outputs/robotwin2_${MODE}}"

EXTRA_ARGS=()
[ -n "${ROBOTWIN_ROOT}" ] && EXTRA_ARGS+=(--robotwin-root "${ROBOTWIN_ROOT}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_robotwin2.py" \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --reasoning-mode "${REASONING_MODE}" \
  --tasks "${TASKS}" \
  --episodes-per-task "${EPISODES_PER_TASK}" \
  --start-seed "${START_SEED}" \
  --max-turns "${MAX_TURNS}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
