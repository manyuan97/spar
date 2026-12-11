#!/usr/bin/env python3
"""End-to-end single-action latency & JSON validity benchmark on RTX 5090D (SM120).

Measures complete wall-clock latency from raw uint8 RGB camera frames + robot state to a
strictly validated JSON action dictionary across multi-turn episodes:
  - libero   (2x 512x512 cameras,  7-DoF single-arm action)
  - robodojo (3x 640x480 cameras, 14-DoF bimanual action)

Modes:
  - ``endpoint`` : Benchmark an already-running OpenAI-compatible vLLM server (e.g. ``serve_5090d.sh``)
  - ``http``     : Spawn a local vLLM OpenAI HTTP server, benchmark end-to-end, and shut it down
  - ``inproc``   : Direct in-process ``vllm.LLM`` execution (zero HTTP/JPEG overhead; supports megakernels)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.edge_5090d.fast_action_engine import MEGAKERNEL_9B_WORKER_EXT, MEGAKERNEL_27B_WORKER_EXT
from spar.inference.edge_engine import (
    DEFAULT_TURN_REMINDER,
    format_robot_system_prompt,
)

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

LIBERO_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)

ROBODOJO_ENV_PROMPT = (
    "Robot and frame:\n"
    "- left_arm and right_arm share one frame. +x points forward, +y to the robot's left, +z up.\n"
    "Cameras:\n"
    "- head: fixed above the robot, looking forward and down.\n"
    "- left_wrist, right_wrist: one on each gripper.\n"
    "Answer format:\n"
    "- Every action lists all four parts (left_arm, right_arm, left_gripper, right_gripper)."
)


def parse_action(text: str) -> tuple[dict[str, dict[str, float]] | None, bool]:
    try:
        text_clean = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        m = JSON_BLOCK_RE.search(text_clean)
        raw = m.group(1) if m else text_clean
        if not raw.startswith("{"):
            idx = raw.find("{")
            if idx >= 0:
                raw = raw[idx:]
        if not raw.endswith("}"):
            ridx = raw.rfind("}")
            if ridx >= 0:
                raw = raw[: ridx + 1]
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not obj:
            return None, False
        out: dict[str, dict[str, float]] = {}
        for part, vals in obj.items():
            if not isinstance(vals, dict) or not vals:
                return None, False
            out[str(part)] = {str(k): float(v) for k, v in vals.items()}
        return out, True
    except Exception:
        return None, False


def flatten_action(act: dict[str, dict[str, float]] | None) -> list[float]:
    if not act:
        return []
    vec = []
    for part in sorted(act.keys()):
        for k in sorted(act[part].keys()):
            vec.append(float(act[part][k]))
    return vec


def build_synthetic_episodes(turns: int = 6, img_scale: float = 1.0) -> list[dict[str, Any]]:
    """Build deterministic multi-turn synthetic RGB episodes when no episodes directory is provided."""
    rng = np.random.default_rng(42)

    def make_rgb(h: int, w: int, seed_val: int) -> np.ndarray:
        if img_scale != 1.0:
            w = max(32, int(round(w * img_scale / 32) * 32))
            h = max(32, int(round(h * img_scale / 32) * 32))
        arr = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
        arr[0, 0, 0] = seed_val & 255
        return arr

    # 1. LIBERO 7-DoF single-arm episode (2x 512x512)
    lib_turns = []
    for ti in range(turns):
        st = {
            "arm": {"x": round(32.0 + 0.8 * ti, 1), "y": round(-4.5 + 0.3 * ti, 1), "z": round(28.0 - 1.2 * ti, 1),
                    "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
            "gripper": {"width": 8.0},
        }
        txt = json.dumps(st) + "\n\n" + DEFAULT_TURN_REMINDER
        lib_turns.append(
            {
                "user_blocks": [
                    {"type": "text", "text": txt + "[agentview]"},
                    {"type": "image"},
                    {"type": "text", "text": "[wrist]"},
                    {"type": "image"},
                ],
                "rgbs": [make_rgb(512, 512, ti * 2), make_rgb(512, 512, ti * 2 + 1)],
                "uuids": [f"libero_t{ti}_c0_{img_scale}", f"libero_t{ti}_c1_{img_scale}"],
                "gt_answer": '```json\n{"arm": {"x": 1.0, "y": 0.0, "z": -1.5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}\n```',
            }
        )

    # 2. RoboDojo 14-DoF bimanual episode (3x 640x480)
    dojo_turns = []
    for ti in range(turns):
        st = {
            "left_arm": {"x": round(24.0 + 0.5 * ti, 1), "y": 18.0, "z": 22.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57},
            "right_arm": {"x": round(24.0 + 0.5 * ti, 1), "y": -18.0, "z": 22.0, "roll": 0.0, "pitch": 0.0, "yaw": 1.57},
            "left_gripper": {"width": 7.5},
            "right_gripper": {"width": 7.5},
        }
        txt = json.dumps(st) + "\n\n" + DEFAULT_TURN_REMINDER
        dojo_turns.append(
            {
                "user_blocks": [
                    {"type": "text", "text": txt + "[head]"},
                    {"type": "image"},
                    {"type": "text", "text": "[left_wrist]"},
                    {"type": "image"},
                    {"type": "text", "text": "[right_wrist]"},
                    {"type": "image"},
                ],
                "rgbs": [
                    make_rgb(480, 640, 100 + ti * 3),
                    make_rgb(480, 640, 101 + ti * 3),
                    make_rgb(480, 640, 102 + ti * 3),
                ],
                "uuids": [
                    f"robodojo_t{ti}_c0_{img_scale}",
                    f"robodojo_t{ti}_c1_{img_scale}",
                    f"robodojo_t{ti}_c2_{img_scale}",
                ],
                "gt_answer": (
                    '```json\n{"left_arm": {"x": 1.0, "y": 0, "z": -1.0, "roll": 0, "pitch": 0, "yaw": 0}, '
                    '"right_arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, '
                    '"left_gripper": {"width": 0}, "right_gripper": {"width": 0}}\n```'
                ),
            }
        )

    return [
        {
            "source": "libero",
            "system": format_robot_system_prompt(
                LIBERO_ENV_PROMPT, "pick up the black bowl between the plate and the ramekin and place it on the plate"
            ),
            "turns": lib_turns,
            "det_prefix": '```json\n{"arm": {"x":',
        },
        {
            "source": "robodojo",
            "system": format_robot_system_prompt(ROBODOJO_ENV_PROMPT, "align the colored blocks along the center line"),
            "turns": dojo_turns,
            "det_prefix": '```json\n{"left_arm": {"x":',
        },
    ]


def load_episodes(ep_dir: Path | None, turns: int = 6, img_scale: float = 1.0) -> list[dict[str, Any]]:
    if ep_dir is None or not (ep_dir / "episodes.json").is_file():
        print("[BENCH] Using built-in synthetic multi-domain episodes (LIBERO + RoboDojo).", flush=True)
        return build_synthetic_episodes(turns=turns, img_scale=img_scale)

    meta = json.loads((ep_dir / "episodes.json").read_text(encoding="utf-8"))
    episodes = []
    for ep in meta:
        msgs = ep["messages"]
        sys_prompt = msgs[0]["content"]
        ep_turns = []
        for i in range(1, len(msgs), 2):
            u_content = msgs[i]["content"]
            gt_ans = msgs[i + 1]["content"]
            rgbs, uuids = [], []
            for blk in u_content:
                if blk["type"] == "image":
                    im_path = ep_dir / blk["image"]
                    with Image.open(im_path) as im:
                        im_rgb = im.convert("RGB")
                        if img_scale != 1.0:
                            nw = max(32, int(round(im_rgb.width * img_scale / 32) * 32))
                            nh = max(32, int(round(im_rgb.height * img_scale / 32) * 32))
                            im_rgb = im_rgb.resize((nw, nh), Image.Resampling.BILINEAR)
                        arr = np.asarray(im_rgb, dtype=np.uint8).copy()
                    rgbs.append(arr)
                    uuids.append(f"{ep['source']}_t{i // 2}_c{len(rgbs)}_{img_scale}")
            ep_turns.append(
                {
                    "user_blocks": u_content,
                    "rgbs": rgbs,
                    "uuids": uuids,
                    "gt_answer": gt_ans,
                }
            )
        gt0 = ep_turns[0]["gt_answer"]
        colon_idx = gt0.find(": ", gt0.find(": {") + 3)
        det_prefix = gt0[: colon_idx + 1] if colon_idx > 0 else "```json\n{"
        episodes.append(
            {
                "source": ep["source"],
                "system": sys_prompt,
                "turns": ep_turns,
                "det_prefix": det_prefix,
            }
        )
    return episodes


def _benchmark_openai_endpoint(
    args: argparse.Namespace,
    base_url: str,
    served_name: str,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark an OpenAI-compatible vLLM endpoint with streaming TTFT & optional BPE-safe prefill."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=args.api_key, max_retries=0)

    def run_one_episode(ep: dict[str, Any], max_turns: int, record: bool, seed_tag: str) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = [{"role": "system", "content": ep["system"]}]
        det_prefix = ep["det_prefix"] if args.prefill_schema_prefix else ""
        results = []

        for ti, turn in enumerate(ep["turns"][:max_turns]):
            t0 = time.perf_counter()
            parts: list[dict[str, Any]] = []
            img_idx = 0
            for blk in turn["user_blocks"]:
                if blk["type"] == "text":
                    parts.append({"type": "text", "text": blk["text"]})
                elif blk["type"] == "image":
                    rgb = turn["rgbs"][img_idx]
                    uuid_key = f"{seed_tag}_{turn['uuids'][img_idx]}"
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    img_part: dict[str, Any] = {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                    if args.uuid_image_cache:
                        img_part["uuid"] = uuid_key
                    parts.append(img_part)
                    img_idx += 1

            req_msgs: list[dict[str, Any]] = []
            for hm in history:
                if hm["role"] == "user" and args.uuid_image_cache and isinstance(hm["content"], list):
                    slim = []
                    for p in hm["content"]:
                        if p.get("type") == "image_url" and "uuid" in p:
                            slim.append({"type": "image_url", "image_url": None, "uuid": p["uuid"]})
                        else:
                            slim.append(p)
                    req_msgs.append({"role": "user", "content": slim})
                else:
                    req_msgs.append(hm)
            req_msgs.append({"role": "user", "content": parts})

            extra_body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}}
            create_kwargs: dict[str, Any] = {
                "model": served_name,
                "messages": req_msgs,
                "temperature": 0.0,
                "max_tokens": 192,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if det_prefix and not args.enable_thinking:
                req_msgs.append({"role": "assistant", "content": det_prefix})
                extra_body["continue_final_message"] = True
                extra_body["add_generation_prompt"] = False
                extra_body["include_stop_str_in_output"] = True
                create_kwargs["stop"] = ["```"]
            create_kwargs["extra_body"] = extra_body

            t_prep = time.perf_counter()
            first_tok_t = None
            ans_chunks: list[str] = []
            comp_tokens = 0
            prompt_tokens = 0
            cached_tokens = 0

            stream = client.chat.completions.create(**create_kwargs)
            for chunk in stream:
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    txt = delta.content or ""
                    if txt and first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if txt:
                        ans_chunks.append(txt)
                if getattr(chunk, "usage", None) is not None:
                    comp_tokens = chunk.usage.completion_tokens or comp_tokens
                    prompt_tokens = chunk.usage.prompt_tokens or prompt_tokens
                    ptd = getattr(chunk.usage, "prompt_tokens_details", None)
                    if ptd and getattr(ptd, "cached_tokens", None) is not None:
                        cached_tokens = ptd.cached_tokens

            gen_txt = "".join(ans_chunks)
            full_ans = (det_prefix + gen_txt) if (det_prefix and not args.enable_thinking) else gen_txt
            act, parse_ok = parse_action(full_ans)
            t_end = time.perf_counter()

            history.append({"role": "user", "content": parts})
            history.append({"role": "assistant", "content": full_ans})

            if record:
                ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
                total_ms = (t_end - t0) * 1000.0
                prep_ms = (t_prep - t0) * 1000.0
                dec_ms = max(0.0, total_ms - ttft_ms)
                results.append(
                    {
                        "source": ep["source"],
                        "turn": ti,
                        "total_ms": total_ms,
                        "prep_ms": prep_ms,
                        "ttft_ms": ttft_ms,
                        "decode_ms": dec_ms,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "completion_tokens": comp_tokens,
                        "parse_ok": parse_ok,
                        "action": act,
                        "action_vec": flatten_action(act),
                        "raw_text": full_ans,
                    }
                )
        return results

    # Warmup (2 turns per episode with unique seed_tag so timed Turn 1 starts cold)
    for wi, ep in enumerate(episodes[:2]):
        run_one_episode(ep, max_turns=min(2, len(ep["turns"])), record=False, seed_tag=f"warmup_{wi}_{time.time_ns()}")

    all_records = []
    for ri in range(args.repeats):
        for ep in episodes:
            all_records.extend(
                run_one_episode(ep, max_turns=args.turns, record=True, seed_tag=f"rep{ri}_{time.time_ns()}")
            )

    return summarize(args, all_records)


def run_http_bench(args: argparse.Namespace, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Spawn a local OpenAI-compatible vLLM server, benchmark end-to-end, and stop cleanly."""
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        args.served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tp),
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(args.gpu_mem),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--limit-mm-per-prompt",
        json.dumps({"image": args.limit_mm_images}),
        "--kernel-config",
        json.dumps({"enable_flashinfer_autotune": False}),
        "--trust-remote-code",
    ]
    cmd.append("--enable-prefix-caching" if args.enable_prefix_caching else "--no-enable-prefix-caching")
    if args.mamba_cache_mode != "none":
        cmd += ["--mamba-cache-mode", args.mamba_cache_mode]
    if args.quantization and args.quantization != "none":
        cmd += ["--quantization", args.quantization]
    if args.kv_cache_dtype != "auto":
        cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
    if args.speculative_config:
        cmd += ["--speculative-config", args.speculative_config]
    if args.extra_server_args:
        cmd += args.extra_server_args.split()

    log_path = Path(args.out).with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)

    print(f"[HTTP] Launching server: {' '.join(cmd)}", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    try:
        t_wait = time.monotonic()
        ready = False
        while time.monotonic() - t_wait < 420:
            if proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-3000:]
                raise RuntimeError(f"vLLM server exited early ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=2) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise TimeoutError("Timed out waiting for vLLM server")
        print(f"[HTTP] Server ready in {time.monotonic() - t_wait:.1f}s", flush=True)
        return _benchmark_openai_endpoint(args, f"http://127.0.0.1:{args.port}/v1", args.served_name, episodes)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass


def run_inproc_bench(args: argparse.Namespace, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Benchmark direct in-process vLLM LLM engine (zero HTTP/JPEG overhead; supports megakernels)."""
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=args.enable_prefix_caching,
        limit_mm_per_prompt={"image": args.limit_mm_images},
        kernel_config={"enable_flashinfer_autotune": False},
    )
    if args.mamba_cache_mode != "none":
        llm_kwargs["mamba_cache_mode"] = args.mamba_cache_mode
    if args.quantization and args.quantization != "none":
        llm_kwargs["quantization"] = args.quantization
    if args.quantization_config:
        llm_kwargs["quantization_config"] = json.loads(args.quantization_config)
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.speculative_config:
        llm_kwargs["speculative_config"] = json.loads(args.speculative_config)
    if args.mm_processor_cache_gb is not None:
        llm_kwargs["mm_processor_cache_gb"] = args.mm_processor_cache_gb
    if args.cudagraph_mode:
        ccfg: dict[str, Any] = {
            "cudagraph_mode": args.cudagraph_mode,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32],
        }
        if args.cudagraph_mm_encoder:
            ccfg["cudagraph_mm_encoder"] = True
        llm_kwargs["compilation_config"] = ccfg
    if args.hf_overrides:
        llm_kwargs["hf_overrides"] = json.loads(args.hf_overrides)
    if args.max_num_batched_tokens > 0:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.megakernel_9b or args.megakernel_27b:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        llm_kwargs["max_num_seqs"] = 1
        llm_kwargs["kv_cache_dtype"] = "fp8_e4m3"
        kv_gb = args.kv_cache_gb if args.kv_cache_gb > 0 else (1.8 if args.megakernel_27b else 6.0)
        llm_kwargs["kv_cache_memory_bytes"] = int(kv_gb * (1024**3))
        llm_kwargs["worker_extension_cls"] = (
            MEGAKERNEL_27B_WORKER_EXT if args.megakernel_27b else MEGAKERNEL_9B_WORKER_EXT
        )
    elif args.kv_cache_gb > 0:
        llm_kwargs["kv_cache_memory_bytes"] = int(args.kv_cache_gb * (1024**3))

    print(f"[INPROC] Initializing LLM with {llm_kwargs}", flush=True)
    llm = LLM(**llm_kwargs)

    def build_turn_prompt(user_blocks: list[dict[str, Any]]) -> str:
        parts = []
        for blk in user_blocks:
            if blk["type"] == "text":
                parts.append(blk["text"])
            elif blk["type"] == "image":
                parts.append(IMG_PLACEHOLDER)
        return "".join(parts)

    def run_one_episode(ep: dict[str, Any], max_turns: int, record: bool, seed_tag: str) -> list[dict[str, Any]]:
        conv_prompt = f"<|im_start|>system\n{ep['system']}<|im_end|>\n"
        ep_images: list[Image.Image] = []
        ep_uuids: list[str] = []
        results = []
        det_prefix = ep["det_prefix"] if args.prefill_schema_prefix else ""

        for ti, turn in enumerate(ep["turns"][:max_turns]):
            t0 = time.perf_counter()
            for rgb, u in zip(turn["rgbs"], turn["uuids"]):
                ep_images.append(Image.fromarray(rgb))
                ep_uuids.append(f"{seed_tag}_{u}")

            u_str = build_turn_prompt(turn["user_blocks"])
            gen_prompt = (
                f"{conv_prompt}<|im_start|>user\n{u_str}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{det_prefix}"
            )
            t_prep = time.perf_counter()

            sp_kwargs: dict[str, Any] = dict(temperature=0.0, max_tokens=192)
            if det_prefix:
                sp_kwargs["stop"] = ["```"]
                sp_kwargs["include_stop_str_in_output"] = True
            sp = SamplingParams(**sp_kwargs)
            out = llm.generate(
                {
                    "prompt": gen_prompt,
                    "multi_modal_data": {"image": ep_images},
                    "multi_modal_uuids": {"image": ep_uuids},
                },
                sampling_params=sp,
                use_tqdm=False,
            )[0]
            gen_txt = out.outputs[0].text
            full_ans = det_prefix + gen_txt
            comp_tokens = len(out.outputs[0].token_ids)
            prompt_tokens = len(out.prompt_token_ids or [])

            act, parse_ok = parse_action(full_ans)
            t_end = time.perf_counter()

            conv_prompt = (
                f"{conv_prompt}<|im_start|>user\n{u_str}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{full_ans}<|im_end|>\n"
            )

            if record:
                total_ms = (t_end - t0) * 1000.0
                prep_ms = (t_prep - t0) * 1000.0
                results.append(
                    {
                        "source": ep["source"],
                        "turn": ti,
                        "total_ms": total_ms,
                        "prep_ms": prep_ms,
                        "ttft_ms": None,
                        "decode_ms": None,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": None,
                        "completion_tokens": comp_tokens,
                        "parse_ok": parse_ok,
                        "action": act,
                        "action_vec": flatten_action(act),
                        "raw_text": full_ans,
                    }
                )
        return results

    for wi, ep in enumerate(episodes):
        run_one_episode(ep, max_turns=min(2, len(ep["turns"])), record=False, seed_tag=f"warmup_{wi}")

    all_records = []
    for ri in range(args.repeats):
        for ep in episodes:
            all_records.extend(
                run_one_episode(ep, max_turns=args.turns, record=True, seed_tag=f"rep_{ri}_{time.time_ns()}")
            )

    return summarize(args, all_records)


def summarize(args: argparse.Namespace, records: list[dict[str, Any]]) -> dict[str, Any]:
    t1 = [r["total_ms"] for r in records if r["turn"] == 0]
    tw = [r["total_ms"] for r in records if r["turn"] > 0]
    all_ms = [r["total_ms"] for r in records]

    by_src = {}
    for src in sorted({r["source"] for r in records}):
        sr_t1 = [r["total_ms"] for r in records if r["source"] == src and r["turn"] == 0]
        sr_tw = [r["total_ms"] for r in records if r["source"] == src and r["turn"] > 0]
        sr_tok = [r["completion_tokens"] for r in records if r["source"] == src]
        sr_ok = [1.0 if r.get("parse_ok", True) else 0.0 for r in records if r["source"] == src]
        by_src[src] = {
            "turn1_ms_mean": round(float(np.mean(sr_t1)), 2) if sr_t1 else None,
            "warm_turns_ms_mean": round(float(np.mean(sr_tw)), 2) if sr_tw else None,
            "warm_turns_ms_p50": round(float(np.median(sr_tw)), 2) if sr_tw else None,
            "avg_completion_tokens": round(float(np.mean(sr_tok)), 1) if sr_tok else None,
            "json_valid_pct": round(100.0 * float(np.mean(sr_ok)), 2) if sr_ok else 0.0,
        }

    parse_rate = float(np.mean([1.0 if r.get("parse_ok", True) else 0.0 for r in records])) if records else 0.0
    acc: dict[str, Any] = {"parse_rate": parse_rate, "json_valid_pct": round(100.0 * parse_rate, 2)}
    if args.ref_json and Path(args.ref_json).is_file():
        ref = json.loads(Path(args.ref_json).read_text(encoding="utf-8"))
        ref_map = {(r["source"], r["turn"]): np.array(r["action_vec"]) for r in ref["records"] if r.get("action_vec")}
        diffs = []
        for r in records:
            key = (r["source"], r["turn"])
            if key in ref_map and r.get("action_vec"):
                v = np.array(r["action_vec"])
                if v.shape == ref_map[key].shape:
                    diffs.append(np.abs(v - ref_map[key]))
        if diffs:
            cat = np.concatenate(diffs)
            acc["mae_vs_ref"] = float(np.mean(cat))
            acc["max_abs_err_vs_ref"] = float(np.max(cat))

    summary = {
        "tag": args.tag,
        "mode": args.mode,
        "model": args.model or args.served_name,
        "base_url": args.base_url if args.mode == "endpoint" else None,
        "tp": args.tp,
        "quantization": args.quantization,
        "kv_cache_dtype": args.kv_cache_dtype,
        "mamba_cache_mode": args.mamba_cache_mode,
        "speculative_config": args.speculative_config,
        "prefill_schema_prefix": args.prefill_schema_prefix,
        "img_scale": args.img_scale,
        "n_calls": len(records),
        "turn1_cold_ms_mean": round(float(np.mean(t1)), 2) if t1 else 0.0,
        "turn2_plus_warm_ms_mean": round(float(np.mean(tw)), 2) if tw else (round(float(np.mean(t1)), 2) if t1 else 0.0),
        "turn2_plus_warm_ms_p50": round(float(np.median(tw)), 2) if tw else (round(float(np.median(t1)), 2) if t1 else 0.0),
        "overall_ms_mean": round(float(np.mean(all_ms)), 2) if all_ms else 0.0,
        "json_valid_pct": round(100.0 * parse_rate, 2),
        "by_source": by_src,
        "accuracy": acc,
        "records": records,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== SPAR 5090D BENCHMARK [{args.tag}] ===\n"
        f"  Mode               : {args.mode}\n"
        f"  Turn 1 (Cold) Mean : {summary['turn1_cold_ms_mean']:.2f} ms\n"
        f"  Turn 2+ (Warm)     : {summary['turn2_plus_warm_ms_mean']:.2f} ms (P50: {summary['turn2_plus_warm_ms_p50']:.2f} ms)\n"
        f"  Overall Mean       : {summary['overall_ms_mean']:.2f} ms ({len(records)} calls)\n"
        f"  JSON Validity      : {summary['json_valid_pct']:.2f}%\n"
        f"  By Source          : {json.dumps(by_src)}\n",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark RTX 5090D single-action latency & JSON validity.")
    p.add_argument("--tag", default="spar_5090d")
    p.add_argument("--mode", choices=["endpoint", "http", "inproc"], default="endpoint")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="Live vLLM endpoint for --mode endpoint.")
    p.add_argument("--served-name", default="spar-9b", help="Served model name for endpoint/http modes.")
    p.add_argument("--api-key", default="unused")
    p.add_argument("--model", default="", help="Model checkpoint path for http/inproc modes.")
    p.add_argument("--episodes-dir", default="", help="Optional multi-turn episodes directory (synthetic if omitted).")
    p.add_argument("--out", default="", help="Optional JSON output report path.")
    p.add_argument("--ref-json", default="")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.88)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=2)
    p.add_argument("--enable-prefix-caching", action="store_true", default=True)
    p.add_argument("--no-prefix-caching", dest="enable_prefix_caching", action="store_false")
    p.add_argument("--mamba-cache-mode", default="align")
    p.add_argument("--quantization", default="none")
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--speculative-config", default="")
    p.add_argument("--mm-processor-cache-gb", type=float, default=None)
    p.add_argument("--cudagraph-mode", default="")
    p.add_argument("--cudagraph-mm-encoder", action="store_true", default=False)
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--prefill-schema-prefix", action="store_true", default=True)
    p.add_argument("--no-prefill-schema-prefix", dest="prefill_schema_prefix", action="store_false")
    p.add_argument("--enable-thinking", action="store_true", default=False)
    p.add_argument("--img-scale", type=float, default=1.0)
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--extra-server-args", default="")
    p.add_argument("--hf-overrides", default="")
    p.add_argument("--quantization-config", default="")
    p.add_argument("--megakernel-9b", action="store_true", default=False)
    p.add_argument("--megakernel-27b", action="store_true", default=False)
    p.add_argument("--kv-cache-gb", type=float, default=0.0)
    p.add_argument("--max-num-batched-tokens", type=int, default=0)
    p.add_argument("--limit-mm-images", type=int, default=64)
    args = p.parse_args()

    ep_dir = Path(args.episodes_dir) if args.episodes_dir else None
    episodes = load_episodes(ep_dir, turns=args.turns, img_scale=args.img_scale)

    if args.mode == "endpoint":
        _benchmark_openai_endpoint(args, args.base_url, args.served_name, episodes)
    elif args.mode == "http":
        if not args.model:
            p.error("--model is required for --mode http")
        run_http_bench(args, episodes)
    else:
        if not args.model:
            p.error("--model is required for --mode inproc")
        run_inproc_bench(args, episodes)


if __name__ == "__main__":
    main()
