#!/usr/bin/env bash
# Stage 3: Multi-Turn Online Agentic RL with FDPO + SCAH on LIBERO (SPAR Section 3.3 & Appendix A)
#
# Launches verl separate-async RL via `python -m spar.rl.main` with:
#   - FDPOTrainer (Frontier-Gated Discounted Causal Return + Trajectory-Balanced Normalization)
#   - FDPOAgentLoop (frontier tracking + Self-Calibrating Adaptive Horizons)
#   - Standalone vLLM rollout replicas + CPU LIBERO simulator pool
#
# Prerequisites:
#   Start Ray first via `examples/train/stage3_fdpo_rl/start_ray_node.sh`.
#   Export LIBERO_PYTHON, LIBERO_MESA_DIR, and LIBERO_CONFIG_PATH pointing to your LIBERO env.
#
# Usage:
#   MODEL_PATH=manyuan97/SPAR-9B-CoSFT OUTPUT_DIR=./outputs/stage3_fdpo_libero \
#     LIBERO_PYTHON=/path/to/libero/bin/python LIBERO_MESA_DIR=/path/to/mesa \
#     LIBERO_CONFIG_PATH=/path/to/libero/etc/libero \
#     bash examples/train/stage3_fdpo_rl/run_fdpo_libero.sh
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd -P)
cd "$REPO_ROOT"

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-manyuan97/SPAR-9B-CoSFT}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/stage3_fdpo_libero}
PYTHON_BIN=${PYTHON_BIN:-python3}
VERL_SRC=${VERL_SRC:-}
RAY_ADDRESS=${RAY_ADDRESS:-auto}

TRAINER_NNODES=${TRAINER_NNODES:-1}
TRAINER_NGPUS=${TRAINER_NGPUS:-4}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
ROLLOUT_NGPUS=${ROLLOUT_NGPUS:-4}
TP=${TP:-1}
SP=${SP:-1}
FSDP_SIZE=${FSDP_SIZE:-$TRAINER_NGPUS}

BATCH=${BATCH:-32}
N=${N:-8}
STEPS=${STEPS:-55}
EPOCHS=${EPOCHS:-100}
LR=${LR:-1.0e-6}
KL_COEF=${KL_COEF:-0.01}
USE_KL_LOSS=${USE_KL_LOSS:-false}   # final flagship runs set false (set true for beta_KL=0.01 ablation)
CLIP_LOW=${CLIP_LOW:-0.20}
CLIP_HIGH=${CLIP_HIGH:-0.28}
ENABLE_THINKING=${ENABLE_THINKING:-false}

MAX_PROMPT=${MAX_PROMPT:-4096}
# Flagship LIBERO RL response budgets: 98304 (Fast 0-CoT) or 131072 (Think CoT)
DEFAULT_MAX_RESPONSE=98304
if [ "${ENABLE_THINKING}" = "true" ]; then DEFAULT_MAX_RESPONSE=131072; fi
MAX_RESPONSE=${MAX_RESPONSE:-$DEFAULT_MAX_RESPONSE}
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
TOK_PER_GPU=${TOK_PER_GPU:-$(((MAX_MODEL_LEN + SP - 1) / SP))}
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-8}
SEQS_PER_AGENT_WORKER=${SEQS_PER_AGENT_WORKER:-8}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
ATTN_IMPL=${ATTN_IMPL:-'{text_config: flash_attention_3, vision_config: flash_attention_2}'}
USE_GPU_BACKEND=${USE_GPU_BACKEND:-true}
ROLLOUT_KERNELS=${ROLLOUT_KERNELS:-null}
FAST_VISION_BF16=${FAST_VISION_BF16:-true}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}

# FDPO & SCAH hyperparameters (SPAR Section 3.3 & Appendix A)
export FDPO_BETA=${FDPO_BETA:-0.50}
export FDPO_GAMMA=${FDPO_GAMMA:-0.94}
export FDPO_ETA=${FDPO_ETA:-1.00}
export FDPO_KAPPA=${FDPO_KAPPA:-0.50}
export FDPO_LEN_WEIGHT_MIN=${FDPO_LEN_WEIGHT_MIN:-0.5}
export FDPO_LEN_WEIGHT_MAX=${FDPO_LEN_WEIGHT_MAX:-2.0}
export FDPO_ADV_CLIP=${FDPO_ADV_CLIP:-5.0}
export FDPO_ENABLE_SCAH=${FDPO_ENABLE_SCAH:-1}
export FDPO_DENSE_STAGNANT_K=${FDPO_DENSE_STAGNANT_K:-24}
export FDPO_BINARY_MIN_SAMPLES=${FDPO_BINARY_MIN_SAMPLES:-8}
export FDPO_BINARY_MIN_CAP=${FDPO_BINARY_MIN_CAP:-36}
export FDPO_BINARY_Q_MULT=${FDPO_BINARY_Q_MULT:-1.5}

EPISODES=${EPISODES:-$REPO_ROOT/spar/rl_engine/envs/libero/configs/libero_all.json}
VAL_EPISODES=${VAL_EPISODES:-$REPO_ROOT/spar/rl_engine/envs/libero/configs/libero_goal_val.json}
TOOL_CONFIG=${TOOL_CONFIG:-$REPO_ROOT/spar/rl_engine/envs/libero/configs/tool_config.yaml}

: "${LIBERO_PYTHON:?set LIBERO_PYTHON to the Python executable of your LIBERO environment}"
: "${LIBERO_MESA_DIR:?set LIBERO_MESA_DIR to the Mesa EGL/llvmpipe prefix}"
LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-}
# ---- end user-adjustable ----

RUN_DIR=$(readlink -m "$OUTPUT_DIR")
mkdir -p "$RUN_DIR" "$RUN_DIR/sim"
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)

# 512x512 LIBERO frame -> 16x16 = 256 visual tokens (32px merged patch)
LIMIT_IMAGES=$((MAX_MODEL_LEN / 256))
EXTERNAL_MODULES="spar.rl_engine.rollout.server,spar.rl_engine.models.qwen3_5.tool_parser"

PY_PATH="$REPO_ROOT/spar/rl_engine/utils/sitecustomize:$REPO_ROOT"
if [ -n "$VERL_SRC" ]; then
  PY_PATH="$PY_PATH:$VERL_SRC"
fi
export PYTHONPATH="$PY_PATH${PYTHONPATH:+:$PYTHONPATH}"
export VERL_USE_EXTERNAL_MODULES="$EXTERNAL_MODULES"
export SPAR_LOG_DIR="$RUN_DIR/sim"
export RAY_ADDRESS
export TOKENIZERS_PARALLELISM=false

RUN_TAG="$(basename "$RUN_DIR")_${START_TIME}_$$"
TRANSFER_QUEUE_NAMESPACE=${TRANSFER_QUEUE_NAMESPACE:-spar_tq_${RUN_TAG}}
FDPO_HORIZON_NAMESPACE=${FDPO_HORIZON_NAMESPACE:-spar_scah_${RUN_TAG}}
SPAR_PROGRESS_NAMESPACE=${SPAR_PROGRESS_NAMESPACE:-spar_prog_${RUN_TAG}}
export TRANSFER_QUEUE_NAMESPACE FDPO_HORIZON_NAMESPACE SPAR_PROGRESS_NAMESPACE

ENV_VAR="++ray_kwargs.ray_init.runtime_env.env_vars"
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$PY_PATH'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH='$RUN_DIR/metrics_$START_TIME.jsonl'"
  "$ENV_VAR.TRANSFER_QUEUE_NAMESPACE='$TRANSFER_QUEUE_NAMESPACE'"
  "$ENV_VAR.SPAR_LOG_DIR='$SPAR_LOG_DIR'"
  "$ENV_VAR.SPAR_PROGRESS_NAMESPACE='$SPAR_PROGRESS_NAMESPACE'"
  "$ENV_VAR.FDPO_HORIZON_NAMESPACE='$FDPO_HORIZON_NAMESPACE'"
  "$ENV_VAR.FDPO_BETA='$FDPO_BETA'"
  "$ENV_VAR.FDPO_GAMMA='$FDPO_GAMMA'"
  "$ENV_VAR.FDPO_ETA='$FDPO_ETA'"
  "$ENV_VAR.FDPO_KAPPA='$FDPO_KAPPA'"
  "$ENV_VAR.FDPO_LEN_WEIGHT_MIN='$FDPO_LEN_WEIGHT_MIN'"
  "$ENV_VAR.FDPO_LEN_WEIGHT_MAX='$FDPO_LEN_WEIGHT_MAX'"
  "$ENV_VAR.FDPO_ADV_CLIP='$FDPO_ADV_CLIP'"
  "$ENV_VAR.FDPO_ENABLE_SCAH='$FDPO_ENABLE_SCAH'"
  "$ENV_VAR.FDPO_DENSE_STAGNANT_K='$FDPO_DENSE_STAGNANT_K'"
  "$ENV_VAR.FDPO_BINARY_MIN_SAMPLES='$FDPO_BINARY_MIN_SAMPLES'"
  "$ENV_VAR.FDPO_BINARY_MIN_CAP='$FDPO_BINARY_MIN_CAP'"
  "$ENV_VAR.FDPO_BINARY_Q_MULT='$FDPO_BINARY_Q_MULT'"
  "$ENV_VAR.LIBERO_PYTHON='$LIBERO_PYTHON'"
  "$ENV_VAR.LIBERO_MESA_DIR='$LIBERO_MESA_DIR'"
  "$ENV_VAR.SHLVL='1'"
)
[ -n "$LIBERO_CONFIG_PATH" ] && RAY_ARGS+=("$ENV_VAR.LIBERO_CONFIG_PATH='$LIBERO_CONFIG_PATH'")
[ -n "${SPAR_CUDA_COMPAT_DIR:-}" ] && RAY_ARGS+=("$ENV_VAR.SPAR_CUDA_COMPAT_DIR='$SPAR_CUDA_COMPAT_DIR'")
[ -n "${LD_LIBRARY_PATH:-}" ] && RAY_ARGS+=("$ENV_VAR.LD_LIBRARY_PATH='$LD_LIBRARY_PATH'")
[ -n "${CUDA_HOME:-}" ] && RAY_ARGS+=("$ENV_VAR.CUDA_HOME='$CUDA_HOME'" "$ENV_VAR.CUDA_PATH='$CUDA_HOME'")

VISION_ARGS=()
if [ "$FAST_VISION_BF16" = "true" ]; then
  VISION_ARGS=(
    ++actor_rollout_ref.actor.fsdp_config.fast_vision_bf16=True
    actor_rollout_ref.actor.fsdp_config.mixed_precision.fp32_modules='[]'
    actor_rollout_ref.rollout.fp32_modules='[A_log]'
  )
fi

"$PYTHON_BIN" -m spar.rl.main \
  +qwen3_5=config \
  run_dir="$RUN_DIR" \
  "data.train_files=[$EPISODES]" \
  "data.val_files=[$VAL_EPISODES]" \
  data.custom_cls.path="$REPO_ROOT/spar/rl_engine/agent_loop/dataset.py" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESPONSE" \
  data.train_batch_size="$BATCH" \
  +data.apply_chat_template_kwargs.enable_thinking="$ENABLE_THINKING" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.trust_remote_code=True \
  "+actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL" \
  actor_rollout_ref.model.use_liger=true \
  actor_rollout_ref.model.enable_activation_offload=False \
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH" \
  actor_rollout_ref.actor.clip_ratio_low="$CLIP_LOW" \
  actor_rollout_ref.actor.clip_ratio_high="$CLIP_HIGH" \
  actor_rollout_ref.actor.use_kl_loss="$USE_KL_LOSS" \
  actor_rollout_ref.actor.kl_loss_coef="$KL_COEF" \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.fsdp_config.use_gpu_backend="$USE_GPU_BACKEND" \
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$SP" \
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE" \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=False \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOK_PER_GPU" \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$TOK_PER_GPU" \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOK_PER_GPU" \
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES" \
  actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_NGPUS" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP" \
  actor_rollout_ref.rollout.n="$N" \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES" \
  actor_rollout_ref.rollout.kernels="$ROLLOUT_KERNELS" \
  +actor_rollout_ref.rollout.custom.lmcache.enable=false \
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization="$GPU_MEM_UTIL" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$REPO_ROOT/spar/rl/fdpo_agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=spar_agent \
  "${VISION_ARGS[@]}" \
  trainer.nnodes="$TRAINER_NNODES" \
  trainer.n_gpus_per_node="$TRAINER_NGPUS" \
  trainer.total_training_steps="$STEPS" \
  trainer.total_epochs="$EPOCHS" \
  trainer.logger="$LOGGER" \
  trainer.project_name=spar-fdpo \
  trainer.experiment_name="$(basename "$RUN_DIR")" \
  trainer.default_local_dir="$RUN_DIR/ckpt" \
  trainer.validation_data_dir="$RUN_DIR/val_dumps" \
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA" \
  run_sizes.seqs_per_agent_worker="$SEQS_PER_AGENT_WORKER" \
  hydra.run.dir="$RUN_DIR/hydra/$START_TIME" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN_DIR/train.log"
