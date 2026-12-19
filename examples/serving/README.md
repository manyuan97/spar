# Serving on RTX 5090D (`SM120`)

Single-GPU edge serving and latency benchmarks for **SPAR-9B** (Qwen3.5-9B) and **SPAR-27B** (Qwen3.8-27B) on 24 GB NVIDIA GeForce RTX 5090D GPUs using [vLLM](https://docs.vllm.ai/) and `spar/edge_5090d`.

| Mode (`PRECISION`) | Quantization / Kernel | Target |
| --- | --- | --- |
| `bf16` | Lossless BF16 | Baseline |
| `fp8` | Zero-export online SM120 FP8 + FP8 KV cache | Drop-in 9B (`TP=1`) |
| `mixed_nvfp4_fp8` | Calibrated `MLP=NVFP4`, `Attn/GDN=FP8`, `ViT=BF16` | 9B (`TP=1`) / 27B (`TP=2`) |
| `megakernel_9b` | 170-SM `sm_120a` persistent C++ megakernel (`~7.8 GiB`) | 9B (`TP=1`, >10 Hz) |
| `megakernel_27b` | 170-SM `sm_120a` persistent C++ megakernel (`~19.6 GiB`) | 27B on 1× 24 GB GPU (`TP=1`) |

## Quantization Export

```bash
# Export 9B mixed_nvfp4_fp8 and mixed_megakernel checkpoints
python -m spar.edge_5090d.build_9b --mode mixed --no-pruned \
  --model /path/to/spar_9b_bf16 --out-root ./exported_models

# Export 27B single-GPU megakernel + TP=2 variants
CUDA_VISIBLE_DEVICES=0,1,2 python -m spar.edge_5090d.build_27b \
  --model /path/to/spar_27b_bf16 --amax-json ./amax_27b.json \
  --out-root ./exported_models --variants megakernel,mixed,mlp_nvfp4
```

## Launch Server

```bash
# 9B persistent megakernel (TP=1, zero-weight suffix speculation)
PRECISION=megakernel_9b SPEC_METHOD=suffix SPEC_TOKENS=7 \
  MODEL_DIR=./exported_models/spar_9b_bf16_mixed_megakernel \
  SERVED_NAME=spar-9b GPUS="0" BASE_PORT=8000 \
  bash examples/serving/serve_5090d.sh

# Drop-in online FP8 on 24/32 GB RTX 5090D (no weight export required; FP32 A_log protected)
PRECISION=fp8 SPEC_TOKENS=24 \
  MODEL_DIR=/path/to/spar_9b_bf16 SERVED_NAME=spar-9b GPUS="0" BASE_PORT=8000 \
  bash examples/serving/serve_5090d.sh

# Full-context BF16 server on 80 GB+ datacenter GPU (exact paper eval parity: 260K context, 1016 images)
EVAL_PROFILE=full_context \
  MODEL_DIR=manyuan97/SPAR-9B-RL-LIBERO-Fast SERVED_NAME=spar-9b GPUS="0" BASE_PORT=8000 \
  bash examples/serving/serve_5090d.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_DIR` | Required | Path to HF or quantized checkpoint |
| `SERVED_NAME` | `spar-9b` | OpenAI served model name |
| `EVAL_PROFILE` | `5090d` | `5090d` (`MAX_MODEL_LEN=24576`, `LIMIT_MM=96`, `PRECISION=fp8`) or `full_context` (`MAX_MODEL_LEN=260096`, `LIMIT_MM=1016`, `PRECISION=bf16`, `SPEC_TOKENS=0`) |
| `PRECISION` | `fp8` (`bf16` in `full_context`) | `bf16`, `fp8`, `nvfp4`, `mixed_nvfp4_fp8`, `megakernel_9b`, `megakernel_27b` |
| `ENFORCE_ALOG_FP32` | `1` | Keeps Qwen3.5 Gated DeltaNet `A_log` in FP32 via standalone `Fp32ModulesWorkerExtension` (no `verl` required) + `PEAR_ROLLOUT_FP32_MODULES=A_log` (recommended alongside `vllm>=0.34.0`) |
| `SPEC_METHOD` / `SPEC_TOKENS` | `suffix` / `24` | Speculative method (`suffix`, `qwen3_5_mtp`) and draft length (`0` disables) |
| `GPUS` / `TP` | `0` / `1` | Space-separated GPU groups and tensor parallel size |
| `BASE_PORT` / `HOST` | `8000` / `127.0.0.1` | Starting HTTP port and bind address |
| `VLLM_BIN` | `vllm` | Path to `vllm` executable |

> **Critical Qwen3.5 Hybrid GDN Note (`vllm>=0.34.0` & `A_log` FP32):** Qwen3.5 stores all 24 `linear_attn.A_log` decay tensors in `float32`. Casting `A_log` to `bfloat16` corrupts Gated DeltaNet recurrent decay on long-horizon rollouts. Use `vllm>=0.34.0` (which natively allocates `A_log` in `float32` and supports OpenAI `uuid` image caching) and keep `ENFORCE_ALOG_FP32=1`. On 24/32 GB RTX 5090D (`MAX_MODEL_LEN=24576`), pass `--compact-window 6 --compact-stride 8` to evaluators for episodes exceeding ~38 turns; on 80 GB+ GPUs, use `EVAL_PROFILE=full_context` for full uncompacted history matching all paper tables.

## Latency & Long-Horizon Benchmarks

```bash
# Benchmark a live OpenAI-compatible server (P50 latency, JSON validity, BPE-safe prefill)
python examples/serving/bench_5090d.py \
  --mode endpoint --base-url http://127.0.0.1:8000/v1 --served-name spar-9b

# Benchmark 40-turn long-horizon latency with Anchored Periodic Vision Compaction (M=8, W=6)
python examples/serving/bench_long_horizon.py \
  --model ./exported_models/spar_9b_bf16_mixed_megakernel \
  --megakernel-9b --periodic-compact-window 6 --periodic-compact-stride 8
```

For multi-GPU RTX 5090D hosts, `serve_5090d.sh` disables FlashInfer autotune (`enable_flashinfer_autotune=false`), staggers worker startup (`STAGGER_SEC=12`), and sets `NCCL_P2P_DISABLE=1` when `TP > 1`.
