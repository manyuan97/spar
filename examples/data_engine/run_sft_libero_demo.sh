#!/usr/bin/env bash
# Stage-2 SFT Data Engine Demo: LIBERO 4-Stage Setpoint Tokenization + Live MuJoCo Closed-Loop Replay
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${LIBERO_DEMO_DIR:-}" ]]; then
  echo "Usage: LIBERO_DEMO_DIR=/path/to/libero_spatial bash examples/data_engine/run_sft_libero_demo.sh" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-/tmp/spar_sft_demo_out}"
NUM_EPISODES="${NUM_EPISODES:-3}"
MAX_FILES="${MAX_FILES:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" "${REPO_ROOT}/examples/data_engine/sft_libero_replay_demo.py" \
    --libero-demo-dir "${LIBERO_DEMO_DIR}" \
    --max-files "${MAX_FILES}" \
    --num-episodes "${NUM_EPISODES}" \
    --out-dir "${OUT_DIR}" \
    "$@"
