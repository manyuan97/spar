# SPAR Physical Data Engine Demos

Runnable reference pipelines for Stage-1 Continual Pre-Training (CPT) data packing and Stage-2 LIBERO replay-verified SFT generation.

## 1. Stage-1 CPT Pipeline (`MeituanRobotics/RoboDesk` + VLM Co-Training + 16K BFD Packing)

Downloads a lightweight slice of [MeituanRobotics/RoboDesk](https://huggingface.co/datasets/MeituanRobotics/RoboDesk) (`robocoin` dual-arm AgileX Cobot Magic + calibrated `droid` for 2D–3D pose grounding), builds all 4 CPT task families (Subtask Multi-Turn Control, Visual IDM, Multi-Step Waypoint Planning, Calibrated 2D–3D Grounding), mixes [LLaVA-OneVision-1.5-Mid-Training-85M](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M), and writes step-stratified (35% robot / 65% VLM) 16,384-token Best-Fit Decreasing (BFD) Pack-Locality shards:

```bash
bash examples/data_engine/run_cpt_data_demo.sh
```

Override defaults with environment variables or CLI flags (e.g., pointing `--vlm-source` to a local Hugging Face mirror):

```bash
VLM_SOURCE=lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M \
NUM_EPISODES=6 \
NUM_VLM_SAMPLES=40 \
OUT_DIR=/tmp/spar_cpt_demo_out \
bash examples/data_engine/run_cpt_data_demo.sh
```

Outputs under `$OUT_DIR`:
- `samples_plan.jsonl` — un-packed 4-task robot + VLM conversations
- `part-0000_tokens.data.npy` & `part-0000_token_types.data.npy` — packed token IDs (`-1` doc sentinels) and loss masks (`31` prompt, `32` supervised)
- `part-0000_metas.data` — per-row `domain`, `cu_seqlens` (block-diagonal attention), `fill_ratio`, and byte spans into `part-0000_frames.bin`
- `part-0000_frames.bin` — contiguous Pack-Locality 32×32-aligned pre-resized JPEGs
- `pack_stats.json` — packing density, token counts, and task breakdown

## 2. Stage-2 SFT Pipeline (LIBERO 4-Stage Tokenization + Live MuJoCo Closed-Loop Replay)

Download raw LIBERO HDF5 demonstrations from the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) (e.g., `python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial`), then run:

```bash
LIBERO_DEMO_DIR=/path/to/libero_spatial \
OUT_DIR=/tmp/spar_sft_demo_out \
bash examples/data_engine/run_sft_libero_demo.sh
```

For each HDF5 demonstration, the script:
1. Runs 4-stage setpoint tokenization (dual-branch $SO(3)$ unwrapping, chord/SLERP segmentation, gripper onset backdating, stationary compression).
2. Replays tokenized macro-steps in live MuJoCo (with contact-normal waypoint recovery on baseline misses) and discards unverified failures.
3. Marks contact-jammed / stalled recovery turns with `loss_mask = 0` while preserving rendered pre-action camera history (`agentview`, `wrist`).
4. Exports verified trajectories to paired `libero_think.jsonl` (compact kinematic CoT) and `libero_fast.jsonl` (0-CoT Fast), plus `replay_summary.json`.
