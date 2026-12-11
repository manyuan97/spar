#!/usr/bin/env bash
# Stage-1 CPT Data Engine Demo: MeituanRobotics/RoboDesk (robocoin + droid) + VLM Co-Training + 16K BFD Packing
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

VLM_SOURCE="${VLM_SOURCE:-lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen3.5-9B}"
OUT_DIR="${OUT_DIR:-/tmp/spar_cpt_demo_out}"
CACHE_DIR="${CACHE_DIR:-/tmp/spar_robodesk_cache}"
NUM_EPISODES="${NUM_EPISODES:-6}"
DROID_EPISODES="${DROID_EPISODES:-2}"
NUM_VLM_SAMPLES="${NUM_VLM_SAMPLES:-40}"

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" "${REPO_ROOT}/examples/data_engine/cpt_robodesk_demo.py" \
    --repo-id "MeituanRobotics/RoboDesk" \
    --subset "datasets/robocoin/data/Cobot_Magic_C1/clean_blackboard" \
    --droid-subset "datasets/droid/data/arrange__block" \
    --num-episodes "${NUM_EPISODES}" \
    --droid-episodes "${DROID_EPISODES}" \
    --vlm-source "${VLM_SOURCE}" \
    --num-vlm-samples "${NUM_VLM_SAMPLES}" \
    --tokenizer "${TOKENIZER}" \
    --packed-length 16384 \
    --robot-ratio 0.35 \
    --cache-dir "${CACHE_DIR}" \
    --out-dir "${OUT_DIR}" \
    "$@"
