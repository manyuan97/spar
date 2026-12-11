#!/usr/bin/env bash
# Stage 1: Embodied Continual Pre-Training (SPAR Section 3.1)
# Trains unmodified Qwen3.5-9B with step-stratified 35% robot / 65% VLM co-training,
# 16K BFD pre-packed shards, sub-document cu_seqlens isolation, and eta_ViT = 0.25 * eta_LLM.
#
# Usage:
#   MODEL_PATH=Qwen/Qwen3.5-9B DATA_DIR=./data/cpt OUTPUT_DIR=./outputs/stage1_cpt \
#     bash examples/train/stage1_cpt/run_cpt.sh
#
# Extra CLI arguments are forwarded to verl.trainer.sft_trainer as Hydra overrides.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd -P)

# ---- user-adjustable ----
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-9B}
DATA_DIR=${DATA_DIR:-./data/cpt}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/stage1_cpt}

EEF_INDEX=${EEF_INDEX:-$DATA_DIR/robot/output.index}
EEF_SELECTION=${EEF_SELECTION:-null}
VLM_INDEX=${VLM_INDEX:-$DATA_DIR/vlm/output.index}
VLM_SELECTION=${VLM_SELECTION:-null}

VLM_PACKED_LEN=${VLM_PACKED_LEN:-8192}
VLM_ROWS_PER_ITEM=${VLM_ROWS_PER_ITEM:-2}
EEF_PACKED_LEN=${EEF_PACKED_LEN:-16384}
EEF_ROWS_PER_ITEM=${EEF_ROWS_PER_ITEM:-1}
EEF_RATIO=${EEF_RATIO:-0.35}
MAX_LEN=${MAX_LEN:-16384}

NGPU=${NGPU:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
SP=${SP:-1}
FSDP_SIZE=${FSDP_SIZE:-$NGPU}
DP_SIZE=$(( (NNODES * NGPU) / SP ))
DP_BLOCK_SIZE=${DP_BLOCK_SIZE:-$DP_SIZE}

BATCH=${BATCH:-$((DP_SIZE * 5))}
STEPS=${STEPS:-1000}
EPOCHS=${EPOCHS:-1}
VIRTUAL_EPOCH_SIZE=${VIRTUAL_EPOCH_SIZE:-$((STEPS * BATCH))}
LR=${LR:-2.0e-5}
VIT_LR_SCALE=${VIT_LR_SCALE:-0.25}
WSD_DECAY_RATIO=${WSD_DECAY_RATIO:-null}
GRAD_CKPT=${GRAD_CKPT:-true}
SUPERVISED_ONLY_HEAD=${SUPERVISED_ONLY_HEAD:-true}
FAST_VISION_BF16=${FAST_VISION_BF16:-true}
BROADCAST_SP_BATCH=${BROADCAST_SP_BATCH:-true}
USE_GPU_BACKEND=${USE_GPU_BACKEND:-true}
ATTN_IMPL=${ATTN_IMPL:-'{text_config: flash_attention_3, vision_config: flash_attention_2}'}
NUM_WORKERS=${NUM_WORKERS:-4}
SAVE_FREQ=${SAVE_FREQ:-200}
TOK_PER_GPU=${TOK_PER_GPU:-$(((MAX_LEN + SP - 1) / SP))}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}

TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
VERL_SRC=${VERL_SRC:-}
LOCAL_DIR=${LOCAL_DIR:-/tmp/spar_cpt_${USER:-$(id -u)}}
OFFSET_CACHE=${OFFSET_CACHE:-$LOCAL_DIR/offsets}
# ---- end user-adjustable ----

mkdir -p "$OUTPUT_DIR" "$LOCAL_DIR" "$OFFSET_CACHE"
cd "$REPO_ROOT"

export LOCAL_DIR
export TOKENIZERS_PARALLELISM=false
export VERL_FILE_LOGGER_PATH="${VERL_FILE_LOGGER_PATH:-$OUTPUT_DIR/metrics.jsonl}"
PY_PREFIX="$REPO_ROOT/spar/rl_engine/utils/sitecustomize:$REPO_ROOT"
if [ -n "$VERL_SRC" ]; then
  PY_PREFIX="$PY_PREFIX:$VERL_SRC"
fi
export PYTHONPATH="$PY_PREFIX${PYTHONPATH:+:$PYTHONPATH}"

if [ "$FAST_VISION_BF16" = "true" ]; then
  VISION_MP_ARGS=(+engine.fast_vision_bf16=True "+engine.mixed_precision={fp32_modules: [], fp32_modules_tf32: true, fp32_residual: true}")
else
  VISION_MP_ARGS=(+engine.fast_vision_bf16=False "+engine.mixed_precision={fp32_modules: [model.visual], fp32_modules_tf32: true, fp32_residual: true}")
fi

EXTRA_ENGINE_ARGS=(
  +engine.supervised_only_head="$SUPERVISED_ONLY_HEAD"
  +engine.split_cu_seqlens_from_position_ids=True
)
[ "$VIT_LR_SCALE" != "null" ] && EXTRA_ENGINE_ARGS+=(+engine.vit_lr_scale="$VIT_LR_SCALE")
[ "$WSD_DECAY_RATIO" != "null" ] && EXTRA_ENGINE_ARGS+=(+engine.wsd_decay_ratio="$WSD_DECAY_RATIO")

DATA_ARGS=(
  data.train_files="$EEF_INDEX"
  data.val_files=null
  data.custom_cls.path="$REPO_ROOT/spar/training/cpt_dataset.py"
  data.custom_cls.name=MixedPackedCPTDataset
  +data.eef_index_path="$EEF_INDEX"
  +data.eef_packed_length="$EEF_PACKED_LEN"
  +data.eef_rows_per_item="$EEF_ROWS_PER_ITEM"
  +data.eef_ratio="$EEF_RATIO"
  +data.dp_block_size="$DP_BLOCK_SIZE"
  +data.virtual_epoch_size="$VIRTUAL_EPOCH_SIZE"
  +data.offset_cache_dir="$OFFSET_CACHE"
  +data.pixel_dtype=bf16
  +data.skip_unreadable_media=True
)
[ -n "$EEF_SELECTION" ] && [ "$EEF_SELECTION" != "null" ] && DATA_ARGS+=(+data.eef_row_selection="$EEF_SELECTION")
if [ -n "$VLM_INDEX" ] && [ "$VLM_INDEX" != "null" ]; then
  DATA_ARGS+=(
    +data.vlm_index_path="$VLM_INDEX"
    +data.vlm_packed_length="$VLM_PACKED_LEN"
    +data.vlm_rows_per_item="$VLM_ROWS_PER_ITEM"
  )
  [ -n "$VLM_SELECTION" ] && [ "$VLM_SELECTION" != "null" ] && DATA_ARGS+=(+data.vlm_row_selection="$VLM_SELECTION")
fi

rendezvous=(--standalone)
log="$OUTPUT_DIR/train.log"
hydra_dir="$OUTPUT_DIR/hydra"
if (( NNODES > 1 )); then
  rendezvous=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:?}")
  log="$OUTPUT_DIR/train-node-$NODE_RANK.log"
  hydra_dir="$OUTPUT_DIR/hydra/node-$NODE_RANK"
fi

"$TORCHRUN_BIN" "${rendezvous[@]}" --nproc_per_node="$NGPU" -m verl.trainer.sft_trainer \
  "${DATA_ARGS[@]}" \
  data.max_length="$MAX_LEN" data.pad_mode=no_padding data.use_dynamic_bsz=True \
  data.max_token_len_per_gpu="$TOK_PER_GPU" data.micro_batch_size_per_gpu=1 \
  data.train_batch_size="$BATCH" data.num_workers="$NUM_WORKERS" \
  data.balance_dp_token=True +data.broadcast_sp_batch="$BROADCAST_SP_BATCH" \
  model.path="$MODEL_PATH" model.trust_remote_code=True model.use_remove_padding=True \
  model.enable_gradient_checkpointing="$GRAD_CKPT" model.enable_activation_offload=False \
  "+model.override_config.attn_implementation=$ATTN_IMPL" \
  model.use_liger=True +model.liger_kwargs.rms_norm=False model.use_fused_kernels=True \
  engine._target_=spar.rl_engine.trainer.config.SparFSDPEngineConfig \
  +engine.kernels=spar.rl_engine.models.qwen3_5.trainer.training_kernels.Qwen3_5TrainingKernels \
  +engine.use_gpu_backend="$USE_GPU_BACKEND" \
  "${VISION_MP_ARGS[@]}" \
  "${EXTRA_ENGINE_ARGS[@]}" \
  engine.strategy=fsdp2 engine.ulysses_sequence_parallel_size="$SP" engine.fsdp_size="$FSDP_SIZE" \
  engine.hsdp_all_reduce_on_last_micro_batch=True \
  engine.param_offload=False engine.optimizer_offload=False engine.optimizer_offload_step=False \
  optim.lr="$LR" optim.weight_decay=0.01 optim.lr_warmup_steps_ratio=0.03 \
  optim.lr_scheduler_type=cosine optim.min_lr_ratio=0.1 optim.clip_grad=1.0 \
  trainer.total_epochs="$EPOCHS" trainer.total_training_steps="$STEPS" \
  trainer.project_name=spar-cpt trainer.experiment_name="$(basename "$OUTPUT_DIR")" \
  trainer.default_local_dir="$OUTPUT_DIR/ckpt" trainer.logger="$LOGGER" \
  trainer.save_freq="$SAVE_FREQ" trainer.test_freq=-1 trainer.max_ckpt_to_keep=2 \
  trainer.n_gpus_per_node="$NGPU" trainer.nnodes="$NNODES" \
  checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
  hydra.run.dir="$hydra_dir" "$@" 2>&1 | tee -a "$log"
