#!/usr/bin/env python3
"""Low-latency in-process single-action VLA inference engine for RTX 5090D / RTX 5090 (SM120).

Combines:
  1. Single-GPU TP=1 execution (eliminating PCIe non-P2P host-bounce AllReduce overhead on 5090D)
  2. Hybrid GDN + Attention prefix caching (``mamba_cache_mode="align"``) + UUID multimodal ViT cache
  3. ``FULL_AND_PIECEWISE`` CUDA Graphs + ``cudagraph_mm_encoder=True`` (27-layer ViT CUDA Graph)
  4. Multiple precision / kernel backends:
       - ``bf16``            : Lossless BF16 baseline
       - ``fp8``             : Zero-export online SM120 ``fp8_per_channel`` + ``fp8_e4m3`` KV cache
       - ``nvfp4``           : Calibrated ModelOpt ``NVFP4 (W4A4)`` (SM120 FP4 Tensor Cores)
       - ``mixed_nvfp4_fp8`` : ``MLP=NVFP4(W4A4)`` + ``Attn/GDN=FP8(W8A8)`` + ``ViT/in_proj_ba=BF16``
       - ``megakernel_9b``   : 170-SM ``sm_120a`` Persistent C++ Megakernel for Qwen3.5-9B (7.8 GiB)
       - ``megakernel_27b``  : 170-SM ``sm_120a`` Persistent C++ Megakernel for Qwen3.8-27B on 1x 24 GB GPU
  5. Deterministic BPE-safe JSON header prefill + zero-weight ``suffix`` or distilled ``qwen3_5_mtp`` speculation
  6. Anchored Periodic Vision Compaction (``M=8, W=6``) for 40--180+ step long-horizon episodes
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spar.edge_5090d.compaction import AnchoredVisualHistory, VisualTurnRecord
from spar.inference.suffix_spec import AnchoredCompactionConfig

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
DEFAULT_REMINDER = (
    "The current camera frames follow. End your response with one json block containing the next action."
)

SELECTIVE_FP8_TARGETS: dict[str, str] = {
    "language_model.model.layers.*.mlp.gate_up_proj": "fp8_per_channel",
    "language_model.model.layers.*.mlp.down_proj": "fp8_per_channel",
    "language_model.model.layers.*.self_attn.qkv_proj": "fp8_per_channel",
    "language_model.model.layers.*.self_attn.o_proj": "fp8_per_channel",
    "language_model.model.layers.*.linear_attn.in_proj_qkvz": "fp8_per_channel",
    "language_model.model.layers.*.linear_attn.out_proj": "fp8_per_channel",
}

MEGAKERNEL_9B_WORKER_EXT = "spar.edge_5090d.kernels.nvfp4_9b.worker_ext.Megakernel9BWorkerExtension"
MEGAKERNEL_27B_WORKER_EXT = "spar.edge_5090d.kernels.nvfp4_27b.worker_ext.Megakernel27BWorkerExtension"
ALOG_FP32_WORKER_EXT = "spar.rl_engine.rollout.vllm_patches.Fp32ModulesWorkerExtension"


class Rtx5090DFastActionEngine:
    """Stateful multi-turn single-action robot control policy engine (zero-CoT Fast mode)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        precision: str = "mixed_nvfp4_fp8",
        speculative_method: str = "suffix",
        speculative_tokens: int = 24,
        cudagraph_mm_encoder: bool = True,
        kv_cache_dtype: str = "auto",
        periodic_compact_window: int = 0,
        periodic_compact_stride: int = 8,
        img_scale: float = 1.0,
        gpu_memory_utilization: float = 0.88,
        max_model_len: int = 24576,
        tp: int = 1,
        enforce_alog_fp32: bool = True,
    ) -> None:
        import warnings
        import vllm
        from vllm import LLM, SamplingParams

        ver_str = str(getattr(vllm, "__version__", "0.0.0"))
        ver_parts = [int(x) for x in ver_str.split(".")[:2] if x.isdigit()]
        if len(ver_parts) >= 2 and tuple(ver_parts) < (0, 34):
            warnings.warn(
                f"Detected vllm=={ver_str} (< 0.34.0). Qwen3.5 Gated DeltaNet requires FP32 A_log and UUID "
                "multimodal caching; upgrade to vllm>=0.34.0 or keep enforce_alog_fp32=True.",
                RuntimeWarning,
                stacklevel=2,
            )

        self._SamplingParams = SamplingParams
        self.img_scale = float(img_scale)
        self.periodic_compact_window = int(periodic_compact_window)
        self.periodic_compact_stride = max(1, int(periodic_compact_stride))

        ct_path = Path(model_dir) / "chat_template.jinja"
        self._reasoning_hdr = ""
        if ct_path.is_file() and "Reasoning effort is set to xhigh." in ct_path.read_text(encoding="utf-8"):
            self._reasoning_hdr = (
                "Reasoning effort is set to xhigh. Please think carefully through the task, "
                "validate key assumptions, consider plausible alternatives, and prioritize "
                "correctness, consistency, and clarity in the final answer.\n\n"
            )

        is_mk = precision in ("megakernel_9b", "megakernel_27b")
        if is_mk:
            os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            speculative_tokens = min(int(speculative_tokens), 7)
        if tp > 1:
            # RTX 5090D disables PCIe P2P BAR access across devices; force host-staged SHM AllReduce.
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            os.environ.setdefault("NCCL_IB_DISABLE", "1")

        if precision == "megakernel_27b" and max_model_len > 8320:
            max_model_len = 8320

        llm_kwargs: dict[str, Any] = dict(
            model=str(model_dir),
            tensor_parallel_size=tp,
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=1 if is_mk else 2,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            mm_processor_cache_gb=1.0 if precision == "megakernel_27b" else 4.0,
            limit_mm_per_prompt={"image": 16 if precision == "megakernel_27b" else 96},
            kernel_config={"enable_flashinfer_autotune": False},
            compilation_config={
                "cudagraph_mode": "NONE" if precision == "megakernel_27b" else "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32],
                "cudagraph_mm_encoder": bool(cudagraph_mm_encoder) and precision != "megakernel_27b",
            },
        )
        if precision == "megakernel_27b":
            llm_kwargs["max_num_batched_tokens"] = 768
        if kv_cache_dtype != "auto":
            llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
        if speculative_tokens > 0:
            llm_kwargs["speculative_config"] = {
                "method": speculative_method,
                "num_speculative_tokens": int(speculative_tokens),
            }

        if precision == "fp8":
            llm_kwargs["quantization"] = "online"
            llm_kwargs["quantization_config"] = {"targets": SELECTIVE_FP8_TARGETS}
            llm_kwargs["kv_cache_dtype"] = "fp8_e4m3"
        elif precision == "nvfp4":
            llm_kwargs["quantization"] = "modelopt_fp4"
        elif precision == "mixed_nvfp4_fp8":
            llm_kwargs["quantization"] = "modelopt_mixed"
        elif precision == "megakernel_9b":
            llm_kwargs["quantization"] = "modelopt_mixed"
            llm_kwargs["kv_cache_dtype"] = "fp8_e4m3"
            llm_kwargs["kv_cache_memory_bytes"] = 6 * (1024**3)
            llm_kwargs["worker_extension_cls"] = MEGAKERNEL_9B_WORKER_EXT
        elif precision == "megakernel_27b":
            llm_kwargs["quantization"] = "modelopt_mixed"
            llm_kwargs["kv_cache_dtype"] = "fp8_e4m3"
            llm_kwargs["kv_cache_memory_bytes"] = int(1.84 * (1024**3))
            llm_kwargs["worker_extension_cls"] = MEGAKERNEL_27B_WORKER_EXT
        elif precision == "int4_w4a16":
            llm_kwargs["quantization"] = "compressed-tensors"
        elif precision != "bf16":
            raise ValueError(f"Unsupported precision={precision!r}")

        if enforce_alog_fp32 and "worker_extension_cls" not in llm_kwargs:
            os.environ.setdefault("PEAR_ROLLOUT_FP32_MODULES", "A_log")
            llm_kwargs["worker_extension_cls"] = ALOG_FP32_WORKER_EXT

        self.llm = LLM(**llm_kwargs)
        self.reset_episode(system_prompt="", schema=None)

    def reset_episode(
        self,
        system_prompt: str,
        schema: dict[str, tuple[str, ...]] | None = None,
        episode_id: str | None = None,
    ) -> None:
        full_sys = self._reasoning_hdr + system_prompt.strip() if self._reasoning_hdr else system_prompt
        self.system_prompt = full_sys
        self.history = AnchoredVisualHistory(
            system_prompt=full_sys,
            compaction=AnchoredCompactionConfig(
                period_m=self.periodic_compact_stride,
                recent_window_w=max(1, self.periodic_compact_window),
                keep_turn_zero=True,
            ),
            enabled=self.periodic_compact_window > 0,
        )
        self.episode_id = episode_id or f"ep_{time.time_ns()}"
        if schema:
            first_part = next(iter(schema.keys()))
            first_qty = schema[first_part][0]
            # End strictly at ':' (no trailing space) so BPE naturally merges ' -' for negative values.
            self.det_prefix = f'```json\n{{"{first_part}": {{"{first_qty}":'
        else:
            self.det_prefix = "```json\n{"

    @property
    def turn_idx(self) -> int:
        return self.history.turn_idx

    def infer_action(
        self,
        state: dict[str, dict[str, float]],
        camera_frames: list[tuple[str, np.ndarray]],
        *,
        reminder: str = DEFAULT_REMINDER,
        temperature: float = 0.0,
    ) -> tuple[dict[str, dict[str, float]], float]:
        """Infer a single action (Fast mode) from robot state + ``(camera_name, uint8_rgb)`` list."""
        t0 = time.perf_counter()
        self.history.maybe_compact()

        cam_chunks: list[str] = []
        turn_imgs: list[Image.Image] = []
        turn_uuids: list[str] = []
        for ci, (cname, rgb) in enumerate(camera_frames):
            im = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
            if self.img_scale != 1.0:
                nw = max(32, int(round(im.width * self.img_scale / 32) * 32))
                nh = max(32, int(round(im.height * self.img_scale / 32) * 32))
                im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            uid = f"{self.episode_id}_t{self.turn_idx}_c{ci}_{self.img_scale}"
            turn_imgs.append(im)
            turn_uuids.append(uid)
            cam_chunks.append(f"[{cname}]{IMG_PLACEHOLDER}")

        u_compact = json.dumps(state) + "\n\n" + reminder
        u_full = u_compact + "".join(cam_chunks)
        req_images = self.history.active_images + turn_imgs
        req_uuids = self.history.active_uuids + turn_uuids
        gen_prompt = (
            f"{self.history.prompt_prefix}<|im_start|>user\n{u_full}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{self.det_prefix}"
        )
        sp = self._SamplingParams(
            temperature=temperature,
            max_tokens=160,
            stop=["```"],
            include_stop_str_in_output=True,
        )
        out = self.llm.generate(
            {
                "prompt": gen_prompt,
                "multi_modal_data": {"image": req_images},
                "multi_modal_uuids": {"image": req_uuids},
            },
            sampling_params=sp,
            use_tqdm=False,
        )[0]
        full_ans = self.det_prefix + out.outputs[0].text
        action = self._parse_json_action(full_ans)

        self.history.append_turn(
            VisualTurnRecord(
                user_full_text=u_full,
                user_compact_text=u_compact,
                images=turn_imgs,
                image_uuids=turn_uuids,
                assistant_text=full_ans,
            )
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return action, wall_ms

    @staticmethod
    def _parse_json_action(text: str) -> dict[str, dict[str, float]]:
        m = JSON_BLOCK_RE.search(text)
        raw = m.group(1) if m else text
        if not raw.startswith("{"):
            raw = raw[raw.find("{") :]
        if not raw.endswith("}"):
            raw = raw[: raw.rfind("}") + 1]
        obj = json.loads(raw)
        return {part: {k: float(v) for k, v in vals.items()} for part, vals in obj.items()}
