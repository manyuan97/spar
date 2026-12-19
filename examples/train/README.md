# Training SPAR

Three-stage training pipeline for unmodified Qwen3.5 backbones:

1. **Stage 1 — Embodied Continual Pre-Training (CPT)**: `stage1_cpt/run_cpt.sh`
2. **Stage 2 — 278K Full-Episode Embodied & VLM Co-SFT**: `stage2_cosft/run_cosft.sh`
3. **Stage 3 — Multi-Turn Online Agentic RL with FDPO + SCAH**: `stage3_fdpo_rl/`

## Prerequisites

Install SPAR and the pinned upstream `verl` patch series:

```bash
pip install -e .
bash spar/rl_engine/patches/verl/apply_verl_patches.sh third_party/verl
pip install --no-deps -e third_party/verl
```

External runtime dependencies (installed from their official repositories):

- **verl** (FSDP2 / Ulysses SP / async PPO engine): https://github.com/volcengine/verl
- **vLLM** (standalone async rollout replicas): https://github.com/vllm-project/vllm
- **LIBERO** (CPU MuJoCo + Mesa EGL software rendering): https://github.com/Lifelong-Robot-Learning/LIBERO
- **RoboDojo** (Isaac Sim bimanual manipulation): https://github.com/HorizonRobotics/RoboDojo
- **PEAR** (upstream distributed multi-turn RL & Qwen3.5 kernels; see `NOTICE`): https://github.com/mit-han-lab/pear

## Stage 1: Continual Pre-Training (CPT)

Trains Qwen3.5-9B on step-stratified pre-packed 16K multimodal NPY shards (`35%` robot / `65%` VLM in Stage 1; `40%` robot / `60%` VLM in Stage 2 annealing) with sub-document `cu_seqlens` isolation, supervised-only `lm_head` projection, `LR=1.5e-5`, `weight_decay=0.01`, `WSD_DECAY_RATIO=0.15`, and `eta_ViT = 0.25 * eta_LLM`.

```bash
MODEL_PATH=Qwen/Qwen3.5-9B \
DATA_DIR=./data/cpt \
OUTPUT_DIR=./outputs/stage1_cpt \
NGPU=8 SP=1 EEF_RATIO=0.35 LR=1.5e-5 VIT_LR_SCALE=0.25 WSD_DECAY_RATIO=0.15 \
  bash examples/train/stage1_cpt/run_cpt.sh
```

Set `VLM_INDEX=null` to train on a robot-only shard index. Extra arguments are forwarded as Hydra overrides to `verl.trainer.sft_trainer`.

## Stage 2: 278K Full-Episode Co-SFT

Trains full multi-turn embodied episodes and general VLM anchors from JSONL exports using `spar.training.sft_dataset.EpisodeSFTDataset` with Ulysses sequence parallelism, contact-jammed turn masking (`meta.masked_turns` or per-message `loss_mask`), and third-person photometric-only augmentation (`VISUAL_AUG_GEOMETRIC=false`). Flagship multi-node Co-SFT used `LR=1.4e-5`, `weight_decay=0.0`, `warmup=5%`, `BATCH=192` (`BATCH=32` on a single 8-GPU node), and unscaled ViT LR (`VIT_LR_SCALE=null`).

```bash
MODEL_PATH=manyuan97/SPAR-9B-CPT \
DATA_DIR=./data/cosft \
TRAIN_JSONL=./data/cosft/train.jsonl \
OUTPUT_DIR=./outputs/stage2_cosft \
NGPU=8 SP=8 MAX_LEN=278528 BATCH=32 LR=1.4e-5 \
  bash examples/train/stage2_cosft/run_cosft.sh
```

## Stage 3: Multi-Turn Online RL (FDPO & DAPO)

Launches asynchronous multi-turn online RL via `python -m spar.rl.main`, combining:

- `spar.rl.fdpo_trainer.FDPOTrainer`: Frontier-Gated Discounted Causal Return (Eq. 2) and Trajectory-Balanced Normalization with batch variance floor (Eq. 3).
- `spar.rl.fdpo_agent_loop.FDPOAgentLoop`: monotone progress frontier tracking and Self-Calibrating Adaptive Horizons (SCAH) via `spar.rl.ray_horizon_registry.FDPOHorizonRegistry`.

### Flagship RL Recipe & Released Checkpoint Provenance

| Released Checkpoint | RL Algorithm | Batch × `G` | `MAX_RESPONSE` | `USE_KL_LOSS` | Notes |
| --- | --- | :---: | :---: | :---: | --- |
| `SPAR-9B-RL-LIBERO-Fast` | **DAPO** (step 55) | `32 × 8` | `98,304` | `false` | 0-CoT Fast (`enable_thinking=false`); FDPO reaches 99.25% peak and faster early convergence |
| `SPAR-9B-RL-LIBERO-Think` | **DAPO** (step 50) | `32 × 8` | `131,072` | `false` | Compact kinematic CoT (`enable_thinking=true`) |
| `SPAR-9B-RL-RoboDojo` | **50/50 Soup** (FDPO s95 + DAPO s75) | `16 × 8` | `163,840` | `false` | 0-CoT Fast dual-arm on active RoboDojo tasks (`0%` external VLM/LIBERO replay) |

> Set `USE_KL_LOSS=true KL_COEF=0.01` to enable the KL-regularized ablation; all scripts keep `actor_rollout_ref.rollout.fp32_modules='[A_log]'` enabled for Qwen3.5 GDN numerical stability.

### 1. Start Ray Cluster

Single-node (shared trainer + rollout + LIBERO CPU slots):

```bash
bash examples/train/stage3_fdpo_rl/start_ray_node.sh combined
```

Multi-node:

```bash
# Head / trainer node
bash examples/train/stage3_fdpo_rl/start_ray_node.sh trainer

# Rollout node (vLLM replicas + LIBERO workers)
bash examples/train/stage3_fdpo_rl/start_ray_node.sh rollout <HEAD_IP>:6379

# RoboDojo simulator node (inside Isaac Sim container)
ROBODOJO_ROOT=/path/to/RoboDojo ROBODOJO_KIT_EXTS_DIR=/path/to/kit_exts \
  bash examples/train/stage3_fdpo_rl/start_ray_node.sh robodojo <HEAD_IP>:6379
```

### 2. Launch FDPO Training

LIBERO:

```bash
MODEL_PATH=manyuan97/SPAR-9B-CoSFT \
OUTPUT_DIR=./outputs/stage3_fdpo_libero \
LIBERO_PYTHON=/path/to/libero/bin/python \
LIBERO_MESA_DIR=/path/to/mesa \
LIBERO_CONFIG_PATH=/path/to/libero/etc/libero \
  bash examples/train/stage3_fdpo_rl/run_fdpo_libero.sh
```

RoboDojo (or joint LIBERO + RoboDojo by passing `TOOL_CONFIG=examples/train/stage3_fdpo_rl/libero_robodojo_tool_config.yaml`):

```bash
MODEL_PATH=manyuan97/SPAR-9B-CoSFT \
OUTPUT_DIR=./outputs/stage3_fdpo_robodojo \
SIM_NNODES=2 GPUS_PER_SIM_NODE=8 ROBODOJO_APPS_PER_GPU=4 \
  bash examples/train/stage3_fdpo_rl/run_fdpo_robodojo.sh
```
