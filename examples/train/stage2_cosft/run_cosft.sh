#!/usr/bin/env bash
# Stage 2: Full-Episode 278K Multi-Task Embodied & VLM Co-SFT (SPAR Section 3.2)
# Trains with FSDP2 + Ulysses sequence parallelism, assistant-only cross-entropy masking,
# contact-jammed turn masking, and third-person photometric-only augmentation.
#
# Usage:
#   MODEL_PATH=manyuan97/SPAR-9B-CPT DATA_DIR=./data/cosft \
#     TRAIN_JSONL=./data/cosft/train.jsonl OUTPUT_DIR=./outputs/stage2_cosft \
#     bash examples/train/stage2_cosft/run_cosft.sh
#
# Extra CLI arguments are forwarded to verl.trainer.sft_trainer as Hydra overrides.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd -P)

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-manyuan97/SPAR-9B-CPT}
DATA_DIR=${DATA_DIR:-./data/cosft}
TRAIN_JSONL=${TRAIN_JSONL:-${DATA_JSONL:-$DATA_DIR/train.jsonl}}
VAL_JSONL=${VAL_JSONL:-}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/stage2_cosft}

EPOCHS=${EPOCHS:-1}
STEPS=${STEPS:-null}
BATCH=${BATCH:-192}            # flagship 128-GPU global batch (set BATCH=32 for single 8-GPU node)
LR=${LR:-1.4e-5}               # flagship Co-SFT LR (weight_decay=0.0, warmup=5%)
VIT_LR_SCALE=${VIT_LR_SCALE:-null}  # null = 1.0 (flagship); set 0.25 to throttle ViT LR
NGPU=${NGPU:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
SP=${SP:-8}
FSDP_SIZE=${FSDP_SIZE:-$NGPU}
MAX_LEN=${MAX_LEN:-278528}
TOK_PER_GPU=${TOK_PER_GPU:-$(((MAX_LEN + SP - 1) / SP))}
NUM_WORKERS=${NUM_WORKERS:-2}

BALANCE_DP_TOKEN=${BALANCE_DP_TOKEN:-true}
BROADCAST_SP_BATCH=${BROADCAST_SP_BATCH:-true}
ACTIVATION_OFFLOAD=${ACTIVATION_OFFLOAD:-false}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
OPTIMIZER_OFFLOAD_STEP=${OPTIMIZER_OFFLOAD_STEP:-false}
FAST_VISION_BF16=${FAST_VISION_BF16:-true}
USE_GPU_BACKEND=${USE_GPU_BACKEND:-true}
ATTN_IMPL=${ATTN_IMPL:-'{text_config: flash_attention_3, vision_config: flash_attention_2}'}
VISUAL_AUG_PROB=${VISUAL_AUG_PROB:-0.50}
VISUAL_AUG_GEOMETRIC=${VISUAL_AUG_GEOMETRIC:-false}
SAVE_FREQ=${SAVE_FREQ:-200}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}

TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
VERL_SRC=${VERL_SRC:-}
LOCAL_DIR=${LOCAL_DIR:-/tmp/spar_cosft_${USER:-$(id -u)}}
# ---- end user-adjustable ----

mkdir -p "$OUTPUT_DIR" "$LOCAL_DIR"
cd "$REPO_ROOT"

export LOCAL_DIR
export TOKENIZERS_PARALLELISM=false
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-$OUTPUT_DIR/metrics.jsonl}"
PY_PREFIX="$REPO_ROOT/spar/rl_engine/utils/sitecustomize:$REPO_ROOT"
if [ -n "$VERL_SRC" ]; then
  PY_PREFIX="$PY_PREFIX:$VERL_SRC"
fi
export PYTHONPATH="$PY_PREFIX${PYTHONPATH:+:$PYTHONPATH}"

VAL_ARGS=(data.val_files=null)
[ -n "$VAL_JSONL" ] && VAL_ARGS=(data.val_files="$VAL_JSONL")

if [ "$FAST_VISION_BF16" = "true" ]; then
  VISION_MP_ARGS=(+engine.fast_vision_bf16=True "+engine.mixed_precision={fp32_modules: [], fp32_modules_tf32: true, fp32_residual: true}")
else
  VISION_MP_ARGS=(+engine.fast_vision_bf16=False "+engine.mixed_precision={fp32_modules: [model.visual], fp32_modules_tf32: true, fp32_residual: true}")
fi

EXTRA_ENGINE_ARGS=()
[ "$VIT_LR_SCALE" != "null" ] && EXTRA_ENGINE_ARGS+=(+engine.vit_lr_scale="$VIT_LR_SCALE")

rendezvous=(--standalone)
log="$OUTPUT_DIR/train.log"
hydra_dir="$OUTPUT_DIR/hydra"
if (( NNODES > 1 )); then
  rendezvous=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:?}")
  log="$OUTPUT_DIR/train-node-$NODE_RANK.log"
  hydra_dir="$OUTPUT_DIR/hydra/node-$NODE_RANK"
fi

"$TORCHRUN_BIN" "${rendezvous[@]}" --nproc_per_node="$NGPU" -m verl.trainer.sft_trainer \
  data.train_files="$TRAIN_JSONL" "${VAL_ARGS[@]}" \
  data.custom_cls.path="$REPO_ROOT/spar/training/sft_dataset.py" data.custom_cls.name=EpisodeSFTDataset \
  +data.image_root="$DATA_DIR" +data.pixel_dtype=bf16 \
  +data.visual_aug_prob="$VISUAL_AUG_PROB" +data.visual_aug_geometric="$VISUAL_AUG_GEOMETRIC" \
  data.max_length="$MAX_LEN" data.pad_mode=no_padding data.use_dynamic_bsz=True \
  data.max_token_len_per_gpu="$TOK_PER_GPU" data.micro_batch_size_per_gpu=1 \
  data.train_batch_size="$BATCH" data.num_workers="$NUM_WORKERS" \
  data.balance_dp_token="$BALANCE_DP_TOKEN" +data.broadcast_sp_batch="$BROADCAST_SP_BATCH" \
  model.path="$MODEL_PATH" model.trust_remote_code=True model.use_remove_padding=True \
  model.enable_gradient_checkpointing=True model.enable_activation_offload="$ACTIVATION_OFFLOAD" \
  "+model.override_config.attn_implementation=$ATTN_IMPL" \
  model.use_liger=True +model.liger_kwargs.rms_norm=False model.use_fused_kernels=True \
  engine._target_=spar.rl_engine.trainer.config.SparFSDPEngineConfig \
  +engine.kernels=spar.rl_engine.models.qwen3_5.trainer.training_kernels.Qwen3_5TrainingKernels \
  +engine.use_gpu_backend="$USE_GPU_BACKEND" \
  "${VISION_MP_ARGS[@]}" \
  "${EXTRA_ENGINE_ARGS[@]}" \
  engine.strategy=fsdp2 engine.ulysses_sequence_parallel_size="$SP" engine.fsdp_size="$FSDP_SIZE" \
  engine.hsdp_all_reduce_on_last_micro_batch=True \
  engine.param_offload=False engine.optimizer_offload="$OPTIMIZER_OFFLOAD" engine.optimizer_offload_step="$OPTIMIZER_OFFLOAD_STEP" \
  optim.lr="$LR" optim.weight_decay=0.0 optim.lr_warmup_steps_ratio=0.05 \
  optim.lr_scheduler_type=cosine optim.min_lr_ratio=0.1 optim.clip_grad=1.0 \
  trainer.total_epochs="$EPOCHS" trainer.total_training_steps="$STEPS" \
  trainer.project_name=spar-cosft trainer.experiment_name="$(basename "$OUTPUT_DIR")" \
  trainer.default_local_dir="$OUTPUT_DIR/ckpt" trainer.logger="$LOGGER" \
  trainer.save_freq="$SAVE_FREQ" trainer.test_freq=-1 trainer.max_ckpt_to_keep=2 \
  trainer.n_gpus_per_node="$NGPU" trainer.nnodes="$NNODES" \
  checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
  hydra.run.dir="$hydra_dir" "$@" 2>&1 | tee -a "$log"
