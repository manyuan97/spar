#!/usr/bin/env bash
# Launch closed-loop LIBERO-Plus OOD evaluation (https://github.com/sylvestf/LIBERO-plus).
#
# Defaults match Paper Table 3 exactly:
#   - Stratified 1,400 clean episodes (4 suites x 7 categories x 50 uniform tasks)
#     excluding the 437 corrupted/out-of-frame entries in bad_tasks.json (inherited from upstream PEAR).
#   - Strips LIBERO-Plus filename variant suffixes on non-language categories, adapts the
#     camera prompt when agentview rotation exceeds 20 deg, and applies deterministic seeded SensorNoise.
#   - T=0.2, top_p=0.95, physics-step governed (MAX_TURNS=0).
#
# Pass FULL_BENCHMARK=1 (or --full) to evaluate the full LIBERO-Plus suite (filtered by bad_tasks.json).
#
# Usage:
#   LIBERO_PLUS_REPO=/path/to/LIBERO-plus MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
#     bash examples/eval/eval_libero_plus.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export BENCHMARK_VARIANT="libero_plus"
export LIBERO_REPO="${LIBERO_PLUS_REPO:-${LIBERO_REPO:-}}"
export SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
export TRIALS_PER_TASK="${TRIALS_PER_TASK:-1}"
export MAX_TURNS="${MAX_TURNS:-0}"
export TEMPERATURE="${TEMPERATURE:-0.2}"
export TOP_P="${TOP_P:-0.95}"
export BAD_TASKS_JSON="${BAD_TASKS_JSON:-${REPO_ROOT}/spar/rl_engine/envs/libero_plus/configs/bad_tasks.json}"
export OUT_JSON="${OUT_JSON:-./eval_outputs/libero_plus.json}"

if [ "${FULL_BENCHMARK:-0}" = "1" ]; then
  export EPISODES_JSON=""
else
  export EPISODES_JSON="${EPISODES_JSON:-${REPO_ROOT}/spar/rl_engine/envs/libero_plus/configs/libero_plus_strat1400.json}"
fi

exec bash "${SCRIPT_DIR}/eval_libero.sh" "$@"
