#!/usr/bin/env bash
# Launch closed-loop LIBERO-Pro 4-perturbation OOD evaluation (https://github.com/Zxy-MLlab/LIBERO-PRO).
#
# Defaults match Paper Table 3 exactly:
#   - 1,510 perturbed episodes across the 4 OOD axes (lan=400, object=370, swap=380, task=360)
#     excluding the 43 unstable/semantically invalid task-trials in bad_tasks.json (inherited from upstream PEAR).
#   - Set INCLUDE_NONE=1 to run the full 1,910-episode split (400 unperturbed `none` + 1,510 OOD);
#     official 4-perturbation OOD macro-average always excludes `none`.
#   - Reads actual BDDL language_instruction for `lan`/`task`, preserves base-suite physics step
#     budgets (Spatial 220, Object 280, Goal 300, Long/10 520), T=0.2, top_p=0.95, MAX_TURNS=0.
#
# Pass FULL_BENCHMARK=1 (or --full) to run all 4 perturbations x 50 trials/task (filtered by bad_tasks.json).
#
# Usage:
#   LIBERO_PRO_REPO=/path/to/LIBERO-PRO MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
#     bash examples/eval/eval_libero_pro.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export BENCHMARK_VARIANT="libero_pro"
export LIBERO_REPO="${LIBERO_PRO_REPO:-${LIBERO_REPO:-}}"
export SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
export PERTURBATIONS="${PERTURBATIONS:-lan,object,swap,task}"
export TRIALS_PER_TASK="${TRIALS_PER_TASK:-50}"
export MAX_TURNS="${MAX_TURNS:-0}"
export TEMPERATURE="${TEMPERATURE:-0.2}"
export TOP_P="${TOP_P:-0.95}"
export BAD_TASKS_JSON="${BAD_TASKS_JSON:-${REPO_ROOT}/spar/rl_engine/envs/libero_pro/configs/bad_tasks.json}"
export OUT_JSON="${OUT_JSON:-./eval_outputs/libero_pro.json}"

if [ "${FULL_BENCHMARK:-0}" = "1" ]; then
  export EPISODES_JSON=""
elif [ "${INCLUDE_NONE:-0}" = "1" ]; then
  export EPISODES_JSON="${EPISODES_JSON:-${REPO_ROOT}/spar/rl_engine/envs/libero_pro/configs/libero_pro_1910.json}"
else
  export EPISODES_JSON="${EPISODES_JSON:-${REPO_ROOT}/spar/rl_engine/envs/libero_pro/configs/libero_pro_1510.json}"
fi

exec bash "${SCRIPT_DIR}/eval_libero.sh" "$@"
