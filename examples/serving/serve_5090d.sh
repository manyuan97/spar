#!/usr/bin/env bash
# Optimized RTX 5090D (SM120) OpenAI-compatible vLLM server launcher for SPAR-9B & Qwen3.8-27B.
#
# Supports:
#   - bf16            : Lossless BF16 baseline
#   - fp8             : Zero-export online SM120 fp8_per_channel + FP8 KV cache
#   - nvfp4           : Calibrated ModelOpt NVFP4 (W4A4)
#   - mixed_nvfp4_fp8 : State-protected MLP=NVFP4 + Attn/GDN=FP8 + ViT=BF16
#   - megakernel_9b   : 170-SM sm_120a persistent C++ Megakernel for 9B (TP=1, ~7.8 GiB)
#   - megakernel_27b  : 170-SM sm_120a persistent C++ Megakernel for 27B (TP=1, 24 GB GPU)
#
# Usage:
#   MODEL_DIR=/path/to/ckpt SERVED_NAME=spar-9b PRECISION=fp8 bash examples/serving/serve_5090d.sh
#   PRECISION=megakernel_9b SPEC_TOKENS=7 bash examples/serving/serve_5090d.sh spar-9b /path/to/ckpt_mixed_megakernel
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SERVED_NAME="${1:-${SERVED_NAME:-spar-9b}}"
MODEL_DIR="${2:-${MODEL_DIR:-}}"
if [ -z "${MODEL_DIR}" ]; then
  echo "Usage: MODEL_DIR=/path/to/model [SERVED_NAME=spar-9b] bash $0 [served_name] [model_dir]" >&2
  exit 1
fi

PRECISION="${PRECISION:-fp8}"           # bf16 | fp8 | nvfp4 | mixed_nvfp4_fp8 | megakernel_9b | megakernel_27b
SPEC_METHOD="${SPEC_METHOD:-suffix}"    # suffix | qwen3_5_mtp
SPEC_TOKENS="${SPEC_TOKENS:-24}"        # 0 disables speculative decoding
TP="${TP:-1}"
HOST="${HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-8000}"
GPUS="${GPUS:-0}"                       # Space-separated GPU groups, e.g. "0" or "0 1" or "0,1 2,3"
STAGGER_SEC="${STAGGER_SEC:-12}"        # Stagger multi-GPU startup to avoid simultaneous PSU transient spikes
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
VLLM_BIN="${VLLM_BIN:-vllm}"
LOG_DIR="${LOG_DIR:-./logs/vllm_5090d}"
CACHE_DIR="${CACHE_DIR:-/tmp/spar_5090d_cache}"
FOREGROUND="${FOREGROUND:-0}"

mkdir -p "${LOG_DIR}" "${CACHE_DIR}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

QUANT_ARGS=()
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MM_CACHE_GB="${MM_CACHE_GB:-4}"
LIMIT_MM="${LIMIT_MM:-{\"image\": 96}}"
COMP_CFG="${COMP_CFG:-{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[1,2,4,8,12,16,24,32],\"cudagraph_mm_encoder\":true}}"
EXTRA_ENV=(PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)

if [ "${TP}" -gt 1 ]; then
  # RTX 5090D disables PCIe P2P BAR access across devices; force host-staged SHM AllReduce.
  EXTRA_ENV+=(NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1)
fi

case "${PRECISION}" in
  bf16)
    ;;
  fp8)
    QCFG='{"targets":{"language_model.model.layers.*.mlp.gate_up_proj":"fp8_per_channel","language_model.model.layers.*.mlp.down_proj":"fp8_per_channel","language_model.model.layers.*.self_attn.qkv_proj":"fp8_per_channel","language_model.model.layers.*.self_attn.o_proj":"fp8_per_channel","language_model.model.layers.*.linear_attn.in_proj_qkvz":"fp8_per_channel","language_model.model.layers.*.linear_attn.out_proj":"fp8_per_channel"}}'
    QUANT_ARGS=(--quantization online --quantization-config "${QCFG}" --kv-cache-dtype fp8_e4m3)
    ;;
  nvfp4)
    QUANT_ARGS=(--quantization modelopt_fp4)
    ;;
  mixed_nvfp4_fp8)
    QUANT_ARGS=(--quantization modelopt_mixed)
    ;;
  megakernel_9b)
    if [ "${SPEC_TOKENS}" -gt 7 ]; then SPEC_TOKENS=7; fi
    MAX_NUM_SEQS=1
    EXTRA_ENV+=(VLLM_USE_V2_MODEL_RUNNER=1)
    QUANT_ARGS=(
      --quantization modelopt_mixed
      --kv-cache-dtype fp8_e4m3
      --kv-cache-memory-bytes 6442450944
      --worker-extension-cls spar.edge_5090d.kernels.nvfp4_9b.worker_ext.Megakernel9BWorkerExtension
    )
    ;;
  megakernel_27b)
    if [ "${SPEC_TOKENS}" -gt 7 ]; then SPEC_TOKENS=7; fi
    MAX_NUM_SEQS=1
    MAX_MODEL_LEN=8320
    MM_CACHE_GB=1
    LIMIT_MM='{"image": 16}'
    COMP_CFG='{"cudagraph_mode":"NONE"}'
    EXTRA_ENV+=(VLLM_USE_V2_MODEL_RUNNER=1)
    QUANT_ARGS=(
      --quantization modelopt_mixed
      --kv-cache-dtype fp8_e4m3
      --kv-cache-memory-bytes 1975684956
      --max-num-batched-tokens 768
      --worker-extension-cls spar.edge_5090d.kernels.nvfp4_27b.worker_ext.Megakernel27BWorkerExtension
    )
    ;;
  *)
    echo "[SPAR 5090D] Unsupported PRECISION=${PRECISION}" >&2
    exit 1
    ;;
esac

SPEC_ARGS=()
if [ "${SPEC_TOKENS}" -gt 0 ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"${SPEC_METHOD}\",\"num_speculative_tokens\":${SPEC_TOKENS}}")
fi
KERNEL_CFG='{"enable_flashinfer_autotune":false}'

idx=0
for gpu in ${GPUS}; do
  if [ "${idx}" -gt 0 ] && [ "${STAGGER_SEC}" -gt 0 ]; then
    sleep "${STAGGER_SEC}"
  fi
  port=$((BASE_PORT + idx))
  gtag="${gpu//,/_}"
  fi_dir="${FLASHINFER_WORKSPACE_BASE:-${CACHE_DIR}/flashinfer_w${gtag}}"
  tr_dir="${TRITON_CACHE_DIR:-${CACHE_DIR}/triton_w${gtag}}"
  vc_dir="${VLLM_CACHE_ROOT:-${CACHE_DIR}/vllm_w${gtag}}"
  mkdir -p "${fi_dir}" "${tr_dir}" "${vc_dir}"
  logf="${LOG_DIR}/vllm_${SERVED_NAME}_gpu${gtag}_p${port}.log"

  CMD=(
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY
    CUDA_VISIBLE_DEVICES="${gpu}"
    FLASHINFER_WORKSPACE_BASE="${fi_dir}"
    TRITON_CACHE_DIR="${tr_dir}"
    VLLM_CACHE_ROOT="${vc_dir}"
    PYTHONPATH="${PYTHONPATH}"
    "${EXTRA_ENV[@]}"
    "${VLLM_BIN}" serve "${MODEL_DIR}"
      --served-model-name "${SERVED_NAME}"
      --host "${HOST}"
      --port "${port}"
      --tensor-parallel-size "${TP}"
      --dtype bfloat16
      --gpu-memory-utilization "${GPU_MEM_UTIL}"
      --max-model-len "${MAX_MODEL_LEN}"
      --max-num-seqs "${MAX_NUM_SEQS}"
      --enable-prefix-caching
      --mamba-cache-mode align
      --mm-processor-cache-gb "${MM_CACHE_GB}"
      --limit-mm-per-prompt "${LIMIT_MM}"
      --compilation-config "${COMP_CFG}"
      --kernel-config "${KERNEL_CFG}"
      "${SPEC_ARGS[@]}"
      "${QUANT_ARGS[@]}"
      --trust-remote-code
  )

  if [ "${FOREGROUND}" = "1" ]; then
    echo "[SPAR 5090D] Starting foreground TP=${TP} (${PRECISION}, spec=${SPEC_METHOD} k=${SPEC_TOKENS}) on GPU=${gpu} ${HOST}:${port}"
    exec "${CMD[@]}"
  else
    setsid "${CMD[@]}" > "${logf}" 2>&1 < /dev/null &
    echo "[SPAR 5090D] Started TP=${TP} (${PRECISION}, spec=${SPEC_METHOD} k=${SPEC_TOKENS}) on GPU=${gpu} ${HOST}:${port} pid=$! log=${logf}"
  fi
  idx=$((idx + 1))
done
