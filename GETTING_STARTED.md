# Getting Started with SPAR

This guide summarizes the end-to-end entrypoints across data processing, training, online RL, single-GPU RTX 5090D serving, and closed-loop evaluation. External simulator installations (LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo) and upstream training dependencies (`verl`, `vLLM`) follow their official repositories.

---

## 1. Install & Verify Core Package

```bash
git clone https://github.com/manyuan97/spar.git && cd spar
pip install -e ".[dev]"
pytest -v
```

---

## 2. Data Engine Demos (`examples/data_engine`)

### Stage 1 CPT Packing Demo (`MeituanRobotics/RoboDesk` + `LLaVA-OneVision-1.5`)

Fetches a small `robocoin` single-embodiment subset and calibrated `droid` trajectories from [`MeituanRobotics/RoboDesk`](https://huggingface.co/datasets/MeituanRobotics/RoboDesk), applies the 4-stage physical setpoint tokenizer + 4 CPT tasks, mixes public VLM samples (`mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M`), and writes 16K BFD pack-locality shards:

```bash
bash examples/data_engine/run_cpt_data_demo.sh
```

### Stage 2 SFT Setpoint Segmentation & Live MuJoCo Replay Demo (`LIBERO`)

Segments raw LIBERO HDF5 demos, replays them in live MuJoCo to drop failed rollouts and mask contact-jammed turns (`loss_mask = 0`), and exports both Think and zero-CoT Fast JSONL conversations:

```bash
LIBERO_DEMO_DIR=/path/to/libero_spatial bash examples/data_engine/run_sft_libero_demo.sh
```

See [`examples/data_engine/README.md`](examples/data_engine/README.md) for full CLI flags.

---

## 3. Training & FDPO Online RL (`examples/train`)

Apply the pinned upstream `verl` patches (`spar/rl_engine/patches/verl/apply_verl_patches.sh`), then launch any of the three stages:

```bash
# Stage 1: Embodied Continual Pre-Training (16K BFD packed shards)
MODEL_PATH=Qwen/Qwen3.5-9B DATA_DIR=./data/cpt_packed \
  bash examples/train/stage1_cpt/run_cpt.sh

# Stage 2: Full-Episode 278K Multi-Source Co-SFT (FSDP2 + Ulysses SP)
MODEL_PATH=manyuan97/SPAR-9B-CPT TRAIN_JSONL=./data/cosft_episodes.jsonl \
  bash examples/train/stage2_cosft/run_cosft.sh

# Stage 3: Multi-Turn FDPO Online RL (FDPOTrainer + SCAH Horizon Registry)
bash examples/train/stage3_fdpo_rl/start_ray_node.sh combined
MODEL_PATH=manyuan97/SPAR-9B-CoSFT bash examples/train/stage3_fdpo_rl/run_fdpo_libero.sh
MODEL_PATH=manyuan97/SPAR-9B-CoSFT bash examples/train/stage3_fdpo_rl/run_fdpo_robodojo.sh
```

See [`examples/train/README.md`](examples/train/README.md) for multi-node Ray setup and hyperparameter details.

---

## 4. Single-GPU RTX 5090D Serving (`examples/serving`)

Build a state-protected mixed FP8/BF16 + calibrated FP4 MLP checkpoint and serve it with the SM120 persistent decode megakernel, hybrid Gated DeltaNet–KV prefix caching, anchored periodic vision compaction ($M=8, W=6$), and zero-weight suffix-tree speculation:

```bash
# Serve 9B with persistent megakernel + suffix speculation on 1x RTX 5090D
PRECISION=megakernel_9b SPEC_METHOD=suffix SPEC_TOKENS=7 \
  MODEL_DIR=/path/to/SPAR-9B-RL-Fast-megakernel SERVED_NAME=spar-9b \
  bash examples/serving/serve_5090d.sh

# Benchmark latency and BPE-safe JSON validity
python examples/serving/bench_5090d.py --mode endpoint --base-url http://127.0.0.1:8000/v1 --served-name spar-9b
```

See [`examples/serving/README.md`](examples/serving/README.md) for 9B/27B checkpoint quantization and 40-turn compaction benchmarks.

---

## 5. Closed-Loop & VLM Evaluation (`examples/eval`)

For exact paper accuracy parity on an 80 GB+ GPU, launch the server with `EVAL_PROFILE=full_context` (`MAX_MODEL_LEN=260096`, `LIMIT_MM='{"image": 1016}'`, `vllm>=0.34.0`, FP32 `A_log` protected); on a 24/32 GB RTX 5090D, pass `--compact-window 6 --compact-stride 8` for long-horizon rollouts.

```bash
# Single-arm LIBERO-2000 / LIBERO-Plus (1,400) / LIBERO-Pro (1,510 4-OOD)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b MODE=fast bash examples/eval/eval_libero.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 LIBERO_PLUS_REPO=/path/to/LIBERO-plus bash examples/eval/eval_libero_plus.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 LIBERO_PRO_REPO=/path/to/LIBERO-PRO bash examples/eval/eval_libero_pro.sh

# Dual-arm RoboDojo (Full-2,092 / Strat-432 / RoboDojo-2) & RoboTwin 2.0 (10-task demo_clean 100 eps)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 ROBOTWIN_ROOT=/path/to/RoboTwin bash examples/eval/eval_robotwin2.sh

# Sequential CALVIN (task_D_D, 100 chains) & 16-Benchmark VLM Audit (59,214 samples)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 CALVIN_REPO=/path/to/calvin CALVIN_DATASET_PATH=/path/to/task_D_D \
  CALVIN_EVAL_SEQUENCES=/path/to/eval_sequences.json bash examples/eval/eval_calvin.sh
MODEL_PATH=manyuan97/SPAR-9B-RL-LIBERO-Think bash examples/eval/eval_vlm16.sh
```

See [`examples/eval/README.md`](examples/eval/README.md) for official upstream simulator setup links.
