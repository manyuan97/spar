# Evaluation

Closed-loop embodied evaluation clients (against any OpenAI-compatible vLLM server or in-process RTX 5090D engine) and the 16-benchmark VLM retention harness matching the exact protocols reported in the SPAR technical report.

## Exact Paper Evaluation Protocols

| Recipe | Benchmark | Paper Split & Episode Count | Sampling & Horizon | Config / Notes |
| --- | --- | --- | --- | --- |
| `eval_libero.sh` | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | 4 suites × 10 tasks × 50 trials = **2,000 eps** | `T=0.2, top_p=0.95`, `MAX_TURNS=0` (official physics steps: Spatial 220, Object 280, Goal 300, Long 520) | `512×512` 2-cam (`agentview`, `wrist`), full history (`EVAL_PROFILE=full_context`) |
| `eval_libero_plus.sh` | [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Stratified **1,400 clean eps** (4 suites × 7 cats × 50 tasks; 437 bad excluded) | `T=0.2, top_p=0.95`, `MAX_TURNS=0` | `libero_plus_strat1400.json` + PEAR's audited `bad_tasks.json` (applied identically across all locally evaluated baselines); strips variant suffixes, adapts rotated camera prompt (>20°), applies seeded `SensorNoise` (inherited from [PEAR](https://github.com/mit-han-lab/pear)) |
| `eval_libero_pro.sh` | [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | **1,510 perturbed OOD eps** (`lan` 400, `object` 370, `swap` 380, `task` 360; 43 bad excluded; `INCLUDE_NONE=1` adds 400 `none` = 1,910) | `T=0.2, top_p=0.95`, `MAX_TURNS=0` | `libero_pro_1510.json` / `libero_pro_1910.json` + PEAR's audited `bad_tasks.json`; reads BDDL `language_instruction` on `lan`/`task`; reports official **4-OOD macro-avg excluding `none`** |
| `eval_robodojo.sh` | [RoboDojo](https://arxiv.org/abs/2607.04434) | **Full-2,092** (all 54 tasks × all unseen `layout_set=0` layouts), **Strat-432** (54 × 8 unseen `layout_set=0`), & **RoboDojo-2** (328 eps `pickup_align_all.json`) | `T=0.5, top_p=0.95`, `MAX_TURNS=0` (simulator `step_lim`), full history (`COMPACT_WINDOW=0`) | `all54_set0_full2092.json` / `all54_set0_432.json` / `pickup_align_all.json`; wired directly to `spar.rl_engine.envs.robodojo.env.RoboDojoEnv` (`arx_x5`, cuRobo IK, 3× `640×480`) |
| `eval_robotwin2.sh` | [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) | **100 eps** (`demo_clean`, 10 tasks × 10 eps, `start_seed=100000`; optional `--mode demo_randomized`) | `T=0.2, top_p=0.95`, `max_turns=45`, Fast mode | Tasks: `beat_block_hammer, blocks_ranking_rgb, click_bell, pick_diverse_bottles, handover_block, move_can_pot, open_laptop, pick_dual_bottles, place_empty_cup, stack_blocks_two`; `mplib_screw`, 3× `640×480` (`Large_D435`) |
| `eval_calvin.sh` | [CALVIN](https://github.com/mees/calvin) | **`calvin_task_D_D`**, **100 5-task chains** (set `NUM_SEQUENCES=1000` for full 1,000-chain eval) | `T=0.2, top_p=0.95`, `max_turns=45`, `EP_LEN=360` physics steps/subtask | Reports avg chain length out of 5 and 1..5 chain success rates; `200×200` static + `84×84` wrist |
| `eval_vlm16.sh` | **16-Bmk VLM Suite** | **59,214 samples** across 16 benchmarks (2 Text, 3 General Vision, 7 Embodied Spatial, 4 2D Pointing) | HF BF16 + FA2, greedy (`do_sample=False`), `enable_thinking=False`, `max_new_tokens=512`, `max_pixels=2097152`, `seed=42` | 5-shot raw-text first-token logprob A/B/C/D for MMLU/CMMLU; `<point>` normalization for 2D pointing; logs empty-output & JSON-action leak rates |
| `eval_robosuite.sh` | [RoboSuite](https://github.com/ARISE-Initiative/robosuite) | Zero-shot 7-DoF Panda (see [ROBOSUITE_GUIDE.md](ROBOSUITE_GUIDE.md)) | `T=0.2`, 1.4.x / 1.5.x compatible | Optional zero-shot cross-sim sanity check |

> **Full-Context vs. 24/32 GB Edge Serving:** All paper accuracy tables were evaluated with full visual history (`EVAL_PROFILE=full_context` in `examples/serving/serve_5090d.sh`: `MAX_MODEL_LEN=260096`, `LIMIT_MM='{"image": 1016}'`, `PRECISION=bf16`, `ENFORCE_ALOG_FP32=1` on an 80 GB+ GPU). On a single 24/32 GB RTX 5090D (`EVAL_PROFILE=5090d`, `MAX_MODEL_LEN=24576`, `LIMIT_MM='{"image": 96}'`), pass `--compact-window 6 --compact-stride 8` to keep >38-turn LIBERO-Long and RoboDojo rollouts within VRAM.

## Quick Start

Start a vLLM policy server first (see [Serving](../serving/README.md)), then launch any evaluation client:

```bash
# 0. Launch full-context BF16 server on 80 GB+ GPU (exact paper parity, FP32 A_log protected)
EVAL_PROFILE=full_context MODEL_DIR=manyuan97/SPAR-9B-RL-LIBERO-Fast SERVED_NAME=spar-9b \
  bash examples/serving/serve_5090d.sh

# 1. LIBERO-2000 (default: T=0.2, top_p=0.95, MAX_TURNS=0 physics-step governed)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b MODE=fast \
  bash examples/eval/eval_libero.sh

# 2. LIBERO-Plus (default: stratified 1,400 clean episodes; pass FULL_BENCHMARK=1 for full suite)
LIBERO_PLUS_REPO=/path/to/LIBERO-plus MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/eval/eval_libero_plus.sh

# 3. LIBERO-Pro (default: 1,510 perturbed OOD episodes; pass INCLUDE_NONE=1 for 1,910 incl. none)
LIBERO_PRO_REPO=/path/to/LIBERO-PRO MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/eval/eval_libero_pro.sh

# 4. RoboDojo (default: live Isaac Sim, Strat-432 unseen layouts, T=0.5, top_p=0.95)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh

#    Full-2,092 (all 54 tasks x all unseen layout_set=0 layouts):
EPISODES_JSON=spar/rl_engine/envs/robodojo/configs/all54_set0_full2092.json \
  ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh

#    RoboDojo-2 (328 pickup_align episodes) or synthetic replay smoke test (no Isaac Sim):
EPISODES_JSON=spar/rl_engine/envs/robodojo/configs/pickup_align_all.json \
  ROBODOJO_ROOT=/path/to/RoboDojo bash examples/eval/eval_robodojo.sh
RUN_MODE=replay MODEL_ENDPOINT=http://127.0.0.1:8000/v1 bash examples/eval/eval_robodojo.sh

# 5. RoboTwin 2.0 (default: 10 tasks x 10 eps = 100 eps demo_clean; optional MODE=demo_randomized)
ROBOTWIN_ROOT=/path/to/RoboTwin MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/eval/eval_robotwin2.sh

# 6. CALVIN (default: calvin_task_D_D, 100 5-task chains, max_turns=45, EP_LEN=360)
CALVIN_REPO=/path/to/calvin CALVIN_DATASET_PATH=/path/to/calvin/task_D_D \
  CALVIN_EVAL_SEQUENCES=/path/to/eval_sequences.json \
  MODEL_ENDPOINT=http://127.0.0.1:8000/v1 bash examples/eval/eval_calvin.sh

# 7. 16-Benchmark VLM Retention Audit (HF BF16 + FA2, greedy, enable_thinking=False)
MODEL_PATH=manyuan97/SPAR-9B-RL-LIBERO-Think MODEL_TAG=spar_9b_think \
  bash examples/eval/eval_vlm16.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ENDPOINT` | `http://127.0.0.1:8000/v1` | OpenAI-compatible vLLM base URL |
| `SERVED_NAME` | `spar-9b` | Served model name on the endpoint |
| `MODE` | `fast` (`demo_clean` for RT2) | Reasoning mode `fast` / `think` (or `demo_clean` / `demo_randomized` for RoboTwin 2.0) |
| `TEMPERATURE` / `TOP_P` | `0.2` / `0.95` (`0.5` for RoboDojo) | Paper sampling parameters |
| `MAX_TURNS` | `0` (LIBERO/RoboDojo), `45` (RT2/CALVIN) | `0` = governed strictly by simulator physics step limits |
| `SIM_PYTHON` | *(current python)* | Optional isolated Python binary with LIBERO / MuJoCo installed |
| `MESA_DIR` | *(empty)* | Optional Mesa `llvmpipe` prefix for headless CPU rendering |
| `OUT_JSON` / `OUT_DIR` | `./eval_outputs/*` | Output summary path |
