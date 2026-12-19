#!/usr/bin/env bash
# Launch closed-loop LIBERO / LIBERO-Plus / LIBERO-Pro evaluation against an
# OpenAI-compatible vLLM server (or in-process RTX 5090D engine).
#
# Paper-aligned defaults:
#   - MAX_TURNS=0 (unlimited macro turns; governed strictly by official LIBERO physics step limits:
#     Spatial 220, Object 280, Goal 300, Long/10 520)
#   - TEMPERATURE=0.2, TOP_P=0.95
#
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b bash examples/eval/eval_libero.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
BENCHMARK_VARIANT="${BENCHMARK_VARIANT:-libero}"             # libero | libero_plus | libero_pro
MODE="${MODE:-fast}"                                         # fast | think
SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
PERTURBATIONS="${PERTURBATIONS:-}"
TASK_IDS="${TASK_IDS:-all}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
MAX_TURNS="${MAX_TURNS:-0}"                                  # 0 = physics-step governed (paper protocol)
TEMPERATURE="${TEMPERATURE:-0.2}"
TOP_P="${TOP_P:-0.95}"
LIBERO_REPO="${LIBERO_REPO:-}"
SIM_PYTHON="${SIM_PYTHON:-}"
MESA_DIR="${MESA_DIR:-}"
EPISODES_JSON="${EPISODES_JSON:-}"
BAD_TASKS_JSON="${BAD_TASKS_JSON:-}"
OUT_JSON="${OUT_JSON:-./eval_outputs/libero.json}"

EXTRA_ARGS=()
[ -n "${LIBERO_REPO}" ] && EXTRA_ARGS+=(--libero-repo "${LIBERO_REPO}")
[ -n "${SIM_PYTHON}" ] && EXTRA_ARGS+=(--sim-python "${SIM_PYTHON}")
[ -n "${MESA_DIR}" ] && EXTRA_ARGS+=(--mesa-dir "${MESA_DIR}")
[ -n "${PERTURBATIONS}" ] && EXTRA_ARGS+=(--perturbations "${PERTURBATIONS}")
[ -n "${EPISODES_JSON}" ] && EXTRA_ARGS+=(--episodes-json "${EPISODES_JSON}")
[ -n "${BAD_TASKS_JSON}" ] && EXTRA_ARGS+=(--bad-tasks-json "${BAD_TASKS_JSON}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_libero.py" \
  --backend http \
  --benchmark-variant "${BENCHMARK_VARIANT}" \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --suites "${SUITES}" \
  --task-ids "${TASK_IDS}" \
  --trials-per-task "${TRIALS_PER_TASK}" \
  --max-turns "${MAX_TURNS}" \
  --temperature "${TEMPERATURE}" \
  --top-p "${TOP_P}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
