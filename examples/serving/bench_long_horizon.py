#!/usr/bin/env python3
"""Long-Horizon (40-Turn, up to ~28K tokens / 80 camera frames) Latency Benchmark on RTX 5090D.

Evaluates single-action (zero-CoT Fast, batch_size=1) latency scaling from Turn 1 to Turn 40:
  1. ``no_cache``            : ``--no-prefix-caching`` (demonstrates O(T^2) prefill growth)
  2. ``bf16_kv_align``       : ``mamba_cache_mode=align`` + BF16 KV cache
  3. ``fp8_kv_megakernel``   : ``mamba_cache_mode=align`` + FP8 KV + 9B SM120 C++ Megakernel
  4. ``anchored_compaction`` : Anchored Periodic Vision Compaction (M=8, W=6) keeping Turn 0 anchor +
                               recent W turns' frames while bounding long-horizon visual context
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.edge_5090d.compaction import AnchoredVisualHistory, VisualTurnRecord
from spar.edge_5090d.fast_action_engine import (
    DEFAULT_REMINDER,
    MEGAKERNEL_9B_WORKER_EXT,
    MEGAKERNEL_27B_WORKER_EXT,
)
from spar.inference.edge_engine import format_robot_system_prompt
from spar.inference.suffix_spec import AnchoredCompactionConfig

IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
DET_PREFIX = '```json\n{"arm": {"x":'


def _load_seed_frames(episodes_dir: Path | None) -> tuple[str, list[np.ndarray], list[str]]:
    if episodes_dir is not None and (episodes_dir / "episodes.json").is_file():
        meta = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
        lib_ep = next((ep for ep in meta if ep.get("source") == "libero"), meta[0])
        sys_prompt = lib_ep["messages"][0]["content"]
        base_frames: list[np.ndarray] = []
        base_texts: list[str] = []
        for i in range(1, len(lib_ep["messages"]), 2):
            txts = []
            for blk in lib_ep["messages"][i]["content"]:
                if blk["type"] == "image":
                    arr = np.asarray(
                        Image.open(episodes_dir / blk["image"]).convert("RGB"), dtype=np.uint8
                    ).copy()
                    base_frames.append(arr)
                elif blk["type"] == "text":
                    txts.append(blk["text"])
            base_texts.append("".join(txts))
        return sys_prompt, base_frames, base_texts

    rng = np.random.default_rng(7)
    sys_prompt = format_robot_system_prompt(
        "- agentview: fixed workspace camera.\n- wrist: gripper camera.",
        "pick up the black bowl and place it on the plate",
    )
    base_frames = [rng.integers(32, 224, size=(512, 512, 3), dtype=np.uint8) for _ in range(4)]
    base_texts = [
        json.dumps(
            {
                "arm": {"x": 32.0 + i, "y": -2.0, "z": 24.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
                "gripper": {"width": 8.0},
            }
        )
        + "\n\n"
        + DEFAULT_REMINDER
        for i in range(4)
    ]
    return sys_prompt, base_frames, base_texts


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark 40-turn long-horizon latency scaling on RTX 5090D.")
    p.add_argument("--tag", default="long_horizon_5090d")
    p.add_argument("--model", required=True)
    p.add_argument("--episodes-dir", default="", help="Optional episodes directory (synthetic frames if omitted).")
    p.add_argument("--out", default="", help="Optional JSON output report path.")
    p.add_argument("--turns", type=int, default=40)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--limit-mm-images", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--enable-prefix-caching", action="store_true", default=True)
    p.add_argument("--no-prefix-caching", dest="enable_prefix_caching", action="store_false")
    p.add_argument("--mamba-cache-mode", default="align")
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--speculative-config", default="")
    p.add_argument("--cudagraph-mode", default="FULL_AND_PIECEWISE")
    p.add_argument("--cudagraph-mm-encoder", action="store_true", default=False)
    p.add_argument("--megakernel-9b", action="store_true", default=False)
    p.add_argument("--megakernel-27b", action="store_true", default=False)
    p.add_argument("--kv-cache-gb", type=float, default=0.0)
    p.add_argument("--max-num-batched-tokens", type=int, default=0)
    p.add_argument("--periodic-compact-window", type=int, default=6, help="W recent visual turns to keep (0=keep all).")
    p.add_argument("--periodic-compact-stride", type=int, default=8, help="Compact every M turns (default 8).")
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    ep_dir = Path(args.episodes_dir) if args.episodes_dir else None
    sys_prompt, base_frames, base_texts = _load_seed_frames(ep_dir)

    mm_limit = args.limit_mm_images if args.limit_mm_images > 0 else (16 if args.megakernel_27b else 96)
    llm_kwargs: dict[str, Any] = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        enable_prefix_caching=args.enable_prefix_caching,
        limit_mm_per_prompt={"image": mm_limit},
        mm_processor_cache_gb=1.0 if args.megakernel_27b else 4.0,
        kernel_config={"enable_flashinfer_autotune": False},
    )
    if args.mamba_cache_mode != "none":
        llm_kwargs["mamba_cache_mode"] = args.mamba_cache_mode
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.speculative_config:
        llm_kwargs["speculative_config"] = json.loads(args.speculative_config)
    if args.cudagraph_mode:
        ccfg: dict[str, Any] = {
            "cudagraph_mode": args.cudagraph_mode,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16],
        }
        if args.cudagraph_mm_encoder:
            ccfg["cudagraph_mm_encoder"] = True
        llm_kwargs["compilation_config"] = ccfg
    if args.max_num_batched_tokens > 0:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.megakernel_9b or args.megakernel_27b:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        llm_kwargs["kv_cache_dtype"] = "fp8_e4m3"
        kv_gb = args.kv_cache_gb if args.kv_cache_gb > 0 else (1.8 if args.megakernel_27b else 6.0)
        llm_kwargs["kv_cache_memory_bytes"] = int(kv_gb * (1024**3))
        llm_kwargs["worker_extension_cls"] = (
            MEGAKERNEL_27B_WORKER_EXT if args.megakernel_27b else MEGAKERNEL_9B_WORKER_EXT
        )

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=160, stop=["```"], include_stop_str_in_output=True)

    # Warmup 2 turns
    for wi in range(2):
        im0 = Image.fromarray(base_frames[0])
        im1 = Image.fromarray(base_frames[1])
        wp = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{base_texts[0]}[agentview]{IMG_PLACEHOLDER}[wrist]{IMG_PLACEHOLDER}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{DET_PREFIX}"
        )
        llm.generate(
            {"prompt": wp, "multi_modal_data": {"image": [im0, im1]}, "multi_modal_uuids": {"image": [f"w{wi}_0", f"w{wi}_1"]}},
            sampling_params=sp,
            use_tqdm=False,
        )

    history = AnchoredVisualHistory(
        system_prompt=sys_prompt,
        compaction=AnchoredCompactionConfig(
            period_m=max(1, args.periodic_compact_stride),
            recent_window_w=max(1, args.periodic_compact_window),
            keep_turn_zero=True,
        ),
        enabled=args.periodic_compact_window > 0,
    )

    records = []
    for ti in range(args.turns):
        t0 = time.perf_counter()
        f0 = base_frames[(2 * ti) % len(base_frames)].copy()
        f1 = base_frames[(2 * ti + 1) % len(base_frames)].copy()
        f0[0, 0, 0] = (int(f0[0, 0, 0]) + ti + 1) & 255
        f1[0, 0, 0] = (int(f1[0, 0, 0]) + ti + 1) & 255
        im0, im1 = Image.fromarray(f0), Image.fromarray(f1)
        u0, u1 = f"lh_{args.tag}_t{ti}_c0", f"lh_{args.tag}_t{ti}_c1"
        txt_state = base_texts[ti % len(base_texts)]
        u_full = f"{txt_state}[agentview]{IMG_PLACEHOLDER}[wrist]{IMG_PLACEHOLDER}"
        u_compact = txt_state

        compacted_this_turn = history.maybe_compact()
        gen_prompt = (
            f"{history.prompt_prefix}<|im_start|>user\n{u_full}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{DET_PREFIX}"
        )
        req_imgs = history.active_images + [im0, im1]
        req_uuids = history.active_uuids + [u0, u1]

        out = llm.generate(
            {"prompt": gen_prompt, "multi_modal_data": {"image": req_imgs}, "multi_modal_uuids": {"image": req_uuids}},
            sampling_params=sp,
            use_tqdm=False,
        )[0]
        full_ans = DET_PREFIX + out.outputs[0].text
        ms = (time.perf_counter() - t0) * 1000.0
        ptoks = len(out.prompt_token_ids or [])
        ctoks = len(out.outputs[0].token_ids)

        history.append_turn(
            VisualTurnRecord(
                user_full_text=u_full,
                user_compact_text=u_compact,
                images=[im0, im1],
                image_uuids=[u0, u1],
                assistant_text=full_ans,
            )
        )

        rec = {
            "turn": ti + 1,
            "prompt_tokens": ptoks,
            "active_images": len(req_imgs),
            "completion_tokens": ctoks,
            "latency_ms": round(ms, 2),
            "compacted": compacted_this_turn,
        }
        records.append(rec)
        if (ti + 1) in (1, 2, 5, 10, 15, 20, 25, 30, 35, 40) or (ti + 1) == args.turns:
            print(
                f"[{args.tag}] Turn {ti + 1:2d}/{args.turns}: prompt_tok={ptoks:5d} imgs={len(req_imgs):2d} "
                f"lat={ms:6.1f} ms (compacted={compacted_this_turn})",
                flush=True,
            )

    def mean_range(t_lo: int, t_hi: int) -> float | None:
        vals = [r["latency_ms"] for r in records if t_lo <= r["turn"] <= t_hi]
        return round(float(np.mean(vals)), 2) if vals else None

    summary = {
        "tag": args.tag,
        "turns": args.turns,
        "turn_1_ms": records[0]["latency_ms"],
        "turns_2_5_ms": mean_range(2, 5),
        "turns_10_15_ms": mean_range(10, 15),
        "turns_20_25_ms": mean_range(20, 25),
        "turns_30_40_ms": mean_range(30, 40),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in records),
        "final_turn_prompt_tokens": records[-1]["prompt_tokens"],
        "final_turn_ms": records[-1]["latency_ms"],
        "records": records,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"=== LONG HORIZON SUMMARY [{args.tag}] ===\n"
        + json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
