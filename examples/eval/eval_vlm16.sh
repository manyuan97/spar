#!/usr/bin/env bash
# Launch the 16-benchmark General + Embodied + 2D Pointing VLM Retention Audit (59,214 samples).
#
# Paper-aligned defaults (Tables 3-6 & VLA Collapse Audit):
#   - HF AutoModelForImageTextToText, BF16, FlashAttention-2
#   - Greedy decoding (do_sample=False), enable_thinking=False, max_new_tokens=512, seed=42
#   - max_pixels=2097152 (min_pixels=65536); PhysBench video 32 frames
#   - First-token logprob A/B/C/D for 5-shot MMLU & CMMLU; <point> regex normalization for 2D pointing
#   - Logs empty-output rate and EEF JSON-action leakage diagnostics
#
# Usage:
#   MODEL_PATH=manyuan97/SPAR-9B-RL-LIBERO-Think MODEL_TAG=spar_9b_think \
#     bash examples/eval/eval_vlm16.sh
#
# Multi-GPU sharding (e.g. 8 GPUs):
#   for s in 0 1 2 3 4 5 6 7; do
#     CUDA_VISIBLE_DEVICES=$s SHARD=$s NUM_SHARDS=8 MODEL_PATH=... bash examples/eval/eval_vlm16.sh &
#   done
#   wait
#   python3 examples/eval/eval_vlm16.py --summarize --out-root ./eval_outputs/vlm16 --model-tag spar_9b_think
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local directory or Hugging Face repo ID}"
MODEL_TAG="${MODEL_TAG:-$(basename "${MODEL_PATH}")}"
OUT_ROOT="${OUT_ROOT:-./eval_outputs/vlm16}"
TASKS="${TASKS:-all}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
DATA_ROOT="${DATA_ROOT:-}"
EMBODIED_EVALKIT_DIR="${EMBODIED_EVALKIT_DIR:-}"

EXTRA_ARGS=()
[ -n "${DATA_ROOT}" ] && EXTRA_ARGS+=(--data-root "${DATA_ROOT}")
[ -n "${EMBODIED_EVALKIT_DIR}" ] && EXTRA_ARGS+=(--embodied-evalkit-dir "${EMBODIED_EVALKIT_DIR}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_vlm16.py" \
  --model-tag "${MODEL_TAG}" \
  --model-path "${MODEL_PATH}" \
  --out-root "${OUT_ROOT}" \
  --tasks "${TASKS}" \
  --shard "${SHARD}" \
  --num-shards "${NUM_SHARDS}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
