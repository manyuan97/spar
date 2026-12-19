<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/spar_logo_dark.svg">
    <img alt="SPAR" src="assets/spar_logo_light.svg" width="236">
  </picture>
</p>

<h3 align="center">
Scaling Native Robot Use in Foundation Models
</h3>

<p align="center">
Manyuan Zhang<sup>*</sup>, Pingrui Zhang, Jinjia Lin, Guanglu Wan, Jie Hu
</p>

<p align="center">
<i>Meituan Robotics</i><br>
<sub><sup>*</sup>Core contributor</sub>
</p>

<p align="center">
| <a href="https://manyuan97.github.io/spar/"><b>Project Page</b></a> | <a href="https://arxiv.org/abs/2612.22941"><b>arXiv</b></a> | <a href="assets/paper/SPAR_Technical_Report.pdf"><b>Paper PDF</b></a> | <a href="https://huggingface.co/collections/manyuan97/spar"><b>Models</b></a> | <a href="GETTING_STARTED.md"><b>Documentation</b></a> |
</p>

<p align="center">
  <img alt="SPAR-9B LIBERO-2000, LIBERO-Plus, and Zero-Shot OOD LIBERO-Pro" src="assets/spar_results_libero.png" width="100%">
</p>

<p align="center">
  <img alt="SPAR-9B 16-Benchmark VLM Audit vs. VLA Collapse" src="assets/spar_results_vlm.png" width="100%">
</p>

<p align="center">
  <img alt="SPAR-9B Dual-Arm RoboDojo Scaling and Single-GPU RTX 5090D Edge Speed" src="assets/spar_results_robodojo_speed.png" width="100%">
</p>

---

## About

SPAR trains unmodified Vision-Language Models (`Qwen3.5-9B` & `Qwen3.8-27B`) to natively control robots in text/JSON—from embodied continual pre-training, multi-source Co-SFT, and multi-turn online RL to single-GPU real-time deployment.

SPAR builds data with:

- Four-stage physical setpoint tokenization ([`spar/data_engine`](spar/data_engine))
- 16K BFD robot–VLM pre-training packing from [RoboDesk](https://huggingface.co/datasets/MeituanRobotics/RoboDesk) ([`examples/data_engine`](examples/data_engine))
- Closed-loop MuJoCo replay verification and jammed-turn loss masking for LIBERO SFT

SPAR trains with:

- Embodied continual pre-training at 16K context ([`examples/train/stage1_cpt`](examples/train/stage1_cpt))
- Full-episode Co-SFT up to 278K context via FSDP2 and Ulysses SP ([`examples/train/stage2_cosft`](examples/train/stage2_cosft))
- Online multi-turn RL with FDPO, TB-Norm, and SCAH on [verl](https://github.com/volcengine/verl) ([`examples/train/stage3_fdpo_rl`](examples/train/stage3_fdpo_rl))

SPAR evaluates with:

- Single-arm: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (2,000 eps), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) (1,400 stratified eps), [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) (1,510 4-OOD eps), [CALVIN](https://github.com/mees/calvin) (`D→D`, 100 chains) ([`examples/eval`](examples/eval))
- Dual-arm: [RoboDojo](https://arxiv.org/abs/2607.04434) (54 tasks / Strat-432 unseen layouts, RoboDojo-2 328 eps), [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (10-task `demo_clean` 100 eps)
- Multimodal retention: 16-benchmark VLM & 2D pointing audit (59,214 samples, `examples/eval/eval_vlm16.sh`)

SPAR deploys with:

- Single-GPU RTX 5090D serving with SM120 persistent megakernels, mixed FP8/FP4 quantization, and suffix speculation ([`spar/edge_5090d`](spar/edge_5090d), [`examples/serving`](examples/serving))
- Closed-loop JSON `ΔEEF` serving interface compatible with AgileX Piper, YAM, and SO-101 stations

## News

- **[2026/12]** Published the technical report on [arXiv (`2612.22941`)](https://arxiv.org/abs/2612.22941) and released the dual-arm RoboDojo RL checkpoint ([`SPAR-9B-RL-RoboDojo`](https://huggingface.co/manyuan97/SPAR-9B-RL-RoboDojo): 12.27% overall / 24/54 non-zero tasks on full RoboDojo, 92.00% RoboDojo-2, 50.00% zero-shot RoboTwin 2.0, 73.00% VLM).
- **[2026/12]** Released the pre-tokenized Stage 1 embodied CPT corpus ([`SPAR-CPT-RoboDesk`](https://huggingface.co/datasets/manyuan97/SPAR-CPT-RoboDesk): 6 open-source RoboDesk sources, 306K episodes, 537.7K packed 16K rows, 8.68B tokens) with relative-path portable indices and balanced sampling presets.
- **[2026/12]** Released open-weight checkpoints (`SPAR-9B-CPT`, `SPAR-9B-CoSFT`, `SPAR-9B-RL-LIBERO-Fast`, `SPAR-9B-RL-LIBERO-Think`) and the simulation-only Co-SFT dataset ([`SPAR-CoSFT-Sim`](https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim)) on [Hugging Face](https://huggingface.co/collections/manyuan97/spar), alongside the [technical report](assets/paper/SPAR_Technical_Report.pdf), [project page](https://manyuan97.github.io/spar/), data engine demos, CPT / Co-SFT / FDPO RL training stack, SM120 RTX 5090D serving engine, and closed-loop evaluation clients.

## Getting Started

### Installation

```bash
git clone https://github.com/manyuan97/spar.git && cd spar
pip install -e ".[dev]"
pytest -v
```

See [GETTING_STARTED.md](GETTING_STARTED.md) for the consolidated end-to-end guide.

### Data Engine

Runnable pipelines for 4-stage physical setpoint tokenization, 16K BFD Pack-Locality sharding (on a public slice of [RoboDesk](https://huggingface.co/datasets/MeituanRobotics/RoboDesk) mixed with [LLaVA-OneVision-1.5](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M)), and LIBERO closed-loop MuJoCo replay verification with stalled-turn loss masking (`loss_mask = 0`). See [`examples/data_engine/README.md`](examples/data_engine/README.md).

```bash
# Stage 1 CPT packing demo (4 CPT tasks + VLM mix -> 16K packed shards)
bash examples/data_engine/run_cpt_data_demo.sh

# Stage 2 LIBERO segmentation + live MuJoCo replay verification (Think & Fast JSONL)
LIBERO_DEMO_DIR=/path/to/libero_spatial bash examples/data_engine/run_sft_libero_demo.sh
```

### Training & Online RL

Full three-stage training stack for unmodified `Qwen3.5-9B`: 16K step-stratified CPT (`eta_ViT = 0.25 * eta_LLM`), 278K full-episode Co-SFT (FSDP2 + Ulysses SP), and asynchronous multi-turn FDPO + SCAH RL on [verl](https://github.com/volcengine/verl) + Ray. Install pinned `verl` patches via `bash spar/rl_engine/patches/verl/apply_verl_patches.sh third_party/verl`, and see [`examples/train/README.md`](examples/train/README.md) for multi-node setup and flags.

```bash
# Stage 1: Embodied CPT (supports downloaded SPAR-CPT-RoboDesk shards)
MODEL_PATH=Qwen/Qwen3.5-9B DATA_DIR=./data/cpt bash examples/train/stage1_cpt/run_cpt.sh

# Stage 2: Full-Episode 278K Multi-Source Co-SFT
MODEL_PATH=manyuan97/SPAR-9B-CPT TRAIN_JSONL=./data/cosft/train.jsonl \
  bash examples/train/stage2_cosft/run_cosft.sh

# Stage 3: Multi-Turn FDPO Online RL (LIBERO / RoboDojo)
bash examples/train/stage3_fdpo_rl/start_ray_node.sh combined
MODEL_PATH=manyuan97/SPAR-9B-CoSFT bash examples/train/stage3_fdpo_rl/run_fdpo_libero.sh
MODEL_PATH=manyuan97/SPAR-9B-CoSFT bash examples/train/stage3_fdpo_rl/run_fdpo_robodojo.sh
```

### Single-GPU RTX 5090D Serving

SM120 single-GPU inference stack supporting zero-export online FP8, calibrated state-protected mixed precision (`MLP=NVFP4`, `Attn/GDN=FP8`, `ViT=BF16`), 170-SM persistent C++ decode megakernels (9B & 27B on 24 GB), zero-weight suffix speculation, and anchored periodic vision compaction (`M=8, W=6`). See [`examples/serving/README.md`](examples/serving/README.md) for export scripts and long-horizon benchmarks.

```bash
# Export 9B mixed megakernel checkpoint (or use PRECISION=fp8 directly without export)
python -m spar.edge_5090d.build_9b --mode mixed --no-pruned \
  --model /path/to/SPAR-9B-RL-LIBERO-Fast --out-root ./exported_models

# Serve OpenAI-compatible policy endpoint on 1x RTX 5090D and benchmark latency
PRECISION=megakernel_9b SPEC_METHOD=suffix SPEC_TOKENS=7 \
  MODEL_DIR=./exported_models/SPAR-9B-RL-LIBERO-Fast_mixed_megakernel SERVED_NAME=spar-9b \
  bash examples/serving/serve_5090d.sh
python examples/serving/bench_5090d.py --mode endpoint --base-url http://127.0.0.1:8000/v1 --served-name spar-9b
```

### Evaluation

Closed-loop evaluation clients against any OpenAI-compatible vLLM policy endpoint (with paper-aligned defaults: `T=0.2, top_p=0.95, MAX_TURNS=0` for LIBERO suites; `T=0.5, top_p=0.95` for RoboDojo; `EVAL_PROFILE=full_context` recommended on 80 GB+ GPUs for full-history parity) plus the 16-benchmark VLM retention harness. See [`examples/eval/README.md`](examples/eval/README.md) for exact task lists, episode counts, and simulator setup links.

```bash
# Single-arm LIBERO-2000 / LIBERO-Plus (1,400) / LIBERO-Pro (1,510 4-OOD)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b MODE=fast bash examples/eval/eval_libero.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 LIBERO_PLUS_REPO=/path/to/LIBERO-plus bash examples/eval/eval_libero_plus.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 LIBERO_PRO_REPO=/path/to/LIBERO-PRO bash examples/eval/eval_libero_pro.sh

# Dual-arm RoboDojo (Strat-432 / RoboDojo-2) & RoboTwin 2.0 (10-task demo_clean 100 eps)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 ROBOTWIN_ROOT=/path/to/RoboTwin bash examples/eval/eval_robotwin2.sh

# Sequential CALVIN (task_D_D, 100 chains) & 16-Benchmark VLM Retention Audit (59,214 samples)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 CALVIN_REPO=/path/to/calvin CALVIN_DATASET_PATH=/path/to/task_D_D \
  CALVIN_EVAL_SEQUENCES=/path/to/eval_sequences.json bash examples/eval/eval_calvin.sh
MODEL_PATH=manyuan97/SPAR-9B-RL-LIBERO-Think bash examples/eval/eval_vlm16.sh
```

## Models & Datasets

| Release | Stage | Mode / Scope | Hugging Face |
| :--- | :--- | :--- | :--- |
| `SPAR-9B-CPT` | Stage 1 CPT | Embodied backbone | [SPAR-9B-CPT](https://huggingface.co/manyuan97/SPAR-9B-CPT) |
| `SPAR-9B-CoSFT` | Stage 2 Co-SFT | Think + 0-CoT | [SPAR-9B-CoSFT](https://huggingface.co/manyuan97/SPAR-9B-CoSFT) |
| `SPAR-9B-RL-LIBERO-Fast` | Stage 3 RL | 0-CoT Fast | [SPAR-9B-RL-LIBERO-Fast](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast) |
| `SPAR-9B-RL-LIBERO-Think` | Stage 3 RL | Think CoT | [SPAR-9B-RL-LIBERO-Think](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Think) |
| `SPAR-9B-RL-RoboDojo` | Stage 3 RL | 0-CoT Dual-Arm (RoboDojo) | [SPAR-9B-RL-RoboDojo](https://huggingface.co/manyuan97/SPAR-9B-RL-RoboDojo) |
| `SPAR-CPT-RoboDesk` | Stage 1 Dataset | 306K real-robot episodes (8.68B tok) | [SPAR-CPT-RoboDesk](https://huggingface.co/datasets/manyuan97/SPAR-CPT-RoboDesk) |
| `SPAR-CoSFT-Sim` | Stage 2 Dataset | 33.6K simulation-only episodes | [SPAR-CoSFT-Sim](https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim) |

## Supported Environments

| Environment | Robot | Simulator | Used for |
| :--- | :--- | :--- | :--- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka | MuJoCo | SFT replay, RL, evaluation (2,000 eps) |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Franka | MuJoCo | OOD evaluation (1,400 stratified eps) |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka | MuJoCo | 4-OOD evaluation (1,510 perturbed eps) |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | Dual-arm ARX | Isaac Sim | Co-SFT, FDPO/DAPO RL, evaluation (Strat-432 / Full-2.1K / RoboDojo-2) |
| [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) | Dual-arm AgileX | SAPIEN | Co-SFT, zero-shot evaluation (10-task `demo_clean` 100 eps) |
| [CALVIN](https://github.com/mees/calvin) | Franka | PyBullet | Co-SFT, sequential evaluation (`D→D`, 100 chains) |
| [RoboDesk](https://huggingface.co/datasets/MeituanRobotics/RoboDesk) | Multi-embodiment | Real-world | CPT data engine |

## Supported Deployment

| Hardware / Robot | Configuration |
| :--- | :--- |
| NVIDIA GeForce RTX 5090D (24 GB) | Single-GPU 9B & 27B inference |
| AgileX Piper · [YAM](https://github.com/i2rt-robotics/i2rt) · [SO-101](https://github.com/TheRobotStudio/SO-ARM100) | Closed-loop real-robot station |

## Acknowledgment

SPAR builds on [PEAR](https://github.com/mit-han-lab/pear), [verl](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), [LMCache](https://github.com/LMCache/LMCache), [Ray](https://github.com/ray-project/ray), and [Qwen3.5](https://huggingface.co/Qwen). Licensed under [Apache 2.0](LICENSE) (see [NOTICE](NOTICE)).

## Citation

```bibtex
@article{zhang2026spar,
  title   = {Scaling Native Robot Use in Foundation Models from Pre-Training to Real-Time Deployment},
  author  = {Zhang, Manyuan and Zhang, Pingrui and Lin, Jinjia and Wan, Guanglu and Hu, Jie},
  journal = {arXiv preprint arXiv:2612.22941},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.22941}
}
```

## Contact

Manyuan Zhang — `zhangmanyuan97@gmail.com`
