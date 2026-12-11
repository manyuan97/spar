<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/spar_logo_dark.svg">
    <img alt="SPAR" src="assets/spar_logo_light.svg" width="236">
  </picture>
</p>

<h3 align="center">
Scaling Native Robot Control in Foundation Models
</h3>

<p align="center">
Manyuan Zhang<sup>*†</sup>, Pingrui Zhang, Jinjia Lin, Guanglu Wan, Jie Hu
</p>

<p align="center">
<i>Meituan Robotics</i>
</p>

<p align="center">
| <a href="https://manyuan97.github.io/spar/"><b>Project Page</b></a> | <a href="assets/paper/SPAR_Technical_Report.pdf"><b>Paper</b></a> | <a href="https://huggingface.co/collections/manyuan97/spar"><b>Models</b></a> | <a href="GETTING_STARTED.md"><b>Documentation</b></a> |
</p>

---

## About

SPAR trains unmodified Vision-Language Models (`Qwen3.5-9B`) to natively control robots in text/JSON—from embodied continual pre-training, multi-source Co-SFT, and multi-turn online RL to single-GPU real-time deployment.

SPAR builds data with:

- Four-stage physical setpoint tokenization ([`spar/data_engine`](spar/data_engine))
- 16K BFD robot–VLM pre-training packing from [RoboDesk](https://huggingface.co/datasets/MeituanRobotics/RoboDesk) ([`examples/data_engine`](examples/data_engine))
- Closed-loop MuJoCo replay verification and jammed-turn loss masking for LIBERO SFT

SPAR trains with:

- Embodied continual pre-training at 16K context ([`examples/train/stage1_cpt`](examples/train/stage1_cpt))
- Full-episode Co-SFT up to 278K context via FSDP2 and Ulysses SP ([`examples/train/stage2_cosft`](examples/train/stage2_cosft))
- Online multi-turn RL with FDPO, TB-Norm, and SCAH on [verl](https://github.com/volcengine/verl) ([`examples/train/stage3_fdpo_rl`](examples/train/stage3_fdpo_rl))

SPAR evaluates with:

- Single-arm: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) ([`examples/eval`](examples/eval))
- Dual-arm: [RoboDojo](https://arxiv.org/abs/2607.04434) (54 tasks on unseen layouts, RoboDojo-2)

SPAR deploys with:

- Single-GPU RTX 5090D serving with SM120 persistent megakernels, mixed FP8/FP4 quantization, and suffix speculation ([`spar/edge_5090d`](spar/edge_5090d), [`examples/serving`](examples/serving))
- Closed-loop JSON `ΔEEF` serving interface compatible with AgileX Piper, YAM, and SO-101 stations

## News

- **[2026/12]** Released the pre-tokenized Stage 1 embodied CPT corpus ([`SPAR-CPT-RoboDesk`](https://huggingface.co/datasets/manyuan97/SPAR-CPT-RoboDesk): 6 open-source RoboDesk sources, 306K episodes, 537.7K packed 16K rows, 8.68B tokens) with relative-path portable indices and balanced sampling presets.
- **[2026/12]** Released open-weight checkpoints (`SPAR-9B-CPT`, `SPAR-9B-CoSFT`, `SPAR-9B-RL-LIBERO-Fast`, `SPAR-9B-RL-LIBERO-Think`) and the simulation-only Co-SFT dataset ([`SPAR-CoSFT-Sim`](https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim)) on [Hugging Face](https://huggingface.co/collections/manyuan97/spar), alongside the [technical report](assets/paper/SPAR_Technical_Report.pdf), [project page](https://manyuan97.github.io/spar/), data engine demos, CPT / Co-SFT / FDPO RL training stack, SM120 RTX 5090D serving engine, and closed-loop evaluation clients.

## Getting Started

```bash
git clone https://github.com/manyuan97/spar.git && cd spar
pip install -e ".[dev]"
pytest -v
```

- [Documentation](GETTING_STARTED.md)
- [Data Engine](examples/data_engine/README.md) · [Training & RL](examples/train/README.md) · [5090D Serving](examples/serving/README.md) · [Evaluation](examples/eval/README.md)

## Models & Datasets

| Release | Stage | Mode / Scope | Hugging Face |
| :--- | :--- | :--- | :--- |
| `SPAR-9B-CPT` | Stage 1 CPT | Embodied backbone | [SPAR-9B-CPT](https://huggingface.co/manyuan97/SPAR-9B-CPT) |
| `SPAR-9B-CoSFT` | Stage 2 Co-SFT | Think + 0-CoT | [SPAR-9B-CoSFT](https://huggingface.co/manyuan97/SPAR-9B-CoSFT) |
| `SPAR-9B-RL-LIBERO-Fast` | Stage 3 RL | 0-CoT Fast | [SPAR-9B-RL-LIBERO-Fast](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Fast) |
| `SPAR-9B-RL-LIBERO-Think` | Stage 3 RL | Think CoT | [SPAR-9B-RL-LIBERO-Think](https://huggingface.co/manyuan97/SPAR-9B-RL-LIBERO-Think) |
| `SPAR-CPT-RoboDesk` | Stage 1 Dataset | 306K real-robot episodes (8.68B tok) | [SPAR-CPT-RoboDesk](https://huggingface.co/datasets/manyuan97/SPAR-CPT-RoboDesk) |
| `SPAR-CoSFT-Sim` | Stage 2 Dataset | 33.6K simulation-only episodes | [SPAR-CoSFT-Sim](https://huggingface.co/datasets/manyuan97/SPAR-CoSFT-Sim) |

## Supported Environments

| Environment | Robot | Simulator | Used for |
| :--- | :--- | :--- | :--- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka | MuJoCo | SFT replay, RL, evaluation |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Franka | MuJoCo | OOD evaluation |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka | MuJoCo | 4-OOD evaluation |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | Dual-arm ARX | Isaac Sim | Co-SFT, FDPO RL, evaluation |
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
  title   = {SPAR: Scaling Native Robot Control in Foundation Models from Pre-Training to Real-Time Deployment},
  author  = {Zhang, Manyuan and Zhang, Pingrui and Lin, Jinjia and Wan, Guanglu and Hu, Jie},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/manyuan97/spar}
}
```

## Contact

Manyuan Zhang — `zhangmanyuan97@gmail.com`
