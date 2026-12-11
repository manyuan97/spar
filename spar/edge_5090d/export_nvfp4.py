#!/usr/bin/env python3
"""Calibrated ModelOpt NVFP4 (W4A4 for SM120 FP4 Tensor Cores, or W4A16_NVFP4) exporter
for Qwen3.5-9B / Qwen3.8-27B on RTX 5090D / RTX 5090 (SM120).

Features:
  - Supports both single-file (``model.safetensors``) and sharded (``model.safetensors.index.json``) HF checkpoints
  - Preserves ``visual.*``, ``lm_head``, ``embed_tokens``, and GDN ``in_proj_a`` / ``in_proj_b`` in lossless BF16
  - Shares global ``weight_scale_2`` and calibrated ``input_scale`` across fused sibling projections
    (``gate+up``, ``q+k+v``, ``in_proj_qkv+z``) for zero fused-scale mismatch loss
  - Automatically upgrades ``processor_config.json`` to ``Qwen2VLImageProcessorFast``
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

E2M1_MAX = 6.0
E4M3_MAX = 448.0
FP4_GLOBAL_DIV = E2M1_MAX * E4M3_MAX  # 2688.0
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def quantize_nvfp4_tensor(
    w_bf16: torch.Tensor, w_scale_2: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix ``[N, K]`` into packed NVFP4 codes and E4M3 block-16 scales."""
    N, K = w_bf16.shape
    assert K % 16 == 0, f"K={K} must be divisible by 16"
    inv_gs = 1.0 / max(w_scale_2, 1e-12)
    codes_out = torch.empty((N, K // 2), dtype=torch.uint8, device="cpu")
    scales_out = torch.empty((N, K // 16), dtype=torch.float8_e4m3fn, device="cpu")

    bounds = torch.tensor(E2M1_BOUNDS, device=device, dtype=torch.float32)
    chunk_rows = 2048
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        cw = w_bf16[r0:r1].to(device=device, dtype=torch.float32).view(r1 - r0, K // 16, 16)
        s_e4m3 = (cw.abs().amax(dim=-1) * (inv_gs / E2M1_MAX)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        s_fp32 = s_e4m3.float() * w_scale_2
        scaled = cw * torch.where(s_fp32 > 0, 1.0 / s_fp32, 0.0).unsqueeze(-1)
        mag = scaled.abs()
        mag_idx = torch.bucketize(mag, bounds, right=False)
        odd_tie = (mag_idx % 2 == 1) & torch.isin(mag, bounds)
        mag_idx = mag_idx + odd_tie.to(mag_idx.dtype)
        c4 = (mag_idx | (torch.signbit(scaled).to(mag_idx.dtype) << 3)).to(torch.uint8).view(r1 - r0, K)
        packed = c4[:, 0::2] | (c4[:, 1::2] << 4)
        codes_out[r0:r1] = packed.cpu()
        scales_out[r0:r1] = s_e4m3.cpu()
    return codes_out, scales_out


def calibrate_input_amax(model_dir: Path, episodes_dir: Path | None) -> dict[str, float]:
    """Run forward activation calibration over multimodal robot episodes (or synthetic fallback)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    act_amax: dict[str, float] = {}
    hooks = []

    def make_hook(name: str):
        def _h(_mod, inp):
            v = float(inp[0].detach().abs().amax().item())
            if v > act_amax.get(name, 0.0):
                act_amax[name] = v

        return _h

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.language_model.layers."):
            hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    dev = next(model.parameters()).device
    with torch.inference_mode():
        if episodes_dir is None or not (episodes_dir / "episodes.json").is_file():
            print("[NVFP4] No calibration episodes provided; using synthetic multimodal pass...", flush=True)
            im = Image.new("RGB", (512, 512), color=(120, 130, 140))
            conv = [
                {"role": "system", "content": "You are controlling a robot."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": '{"arm": {"x": 45.0, "y": 0.0, "z": 26.0}}\n[agentview]'},
                        {"type": "image", "image": im},
                    ],
                },
            ]
            txt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[txt], images=[im], return_tensors="pt").to(dev)
            model(**inputs)
        else:
            print(f"[NVFP4] Running episode activation calibration on {model_dir} ...", flush=True)
            eps = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
            for ep in eps:
                msgs = [ep["messages"][0], ep["messages"][1], ep["messages"][2]]
                conv = [msgs[0]]
                u_blks, imgs = [], []
                for b in msgs[1]["content"]:
                    if b["type"] == "image":
                        im = Image.open(episodes_dir / b["image"]).convert("RGB")
                        imgs.append(im)
                        u_blks.append({"type": "image", "image": im})
                    else:
                        u_blks.append(b)
                conv.append({"role": "user", "content": u_blks})
                conv.append(msgs[2])
                txt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
                inputs = processor(text=[txt], images=imgs, return_tensors="pt").to(dev)
                model(**inputs)

    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return act_amax


class ShardedSafeReader:
    """Lazy tensor reader supporting both single ``model.safetensors`` and sharded checkpoints."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx_file = model_dir / "model.safetensors.index.json"
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            self.key_to_file = {k: model_dir / fn for k, fn in wmap.items()}
        else:
            single = model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.key_to_file = {k: single for k in f.keys()}
        self._handles: dict[Path, Any] = {}

    def keys(self):
        return self.key_to_file.keys()

    def get(self, key: str) -> torch.Tensor:
        fp = self.key_to_file[key]
        h = self._handles.get(fp)
        if h is None:
            h = safe_open(str(fp), framework="pt", device="cpu")
            self._handles[fp] = h
        return h.get_tensor(key)


def export_nvfp4(
    model_dir: Path,
    out_dir: Path,
    algo: str = "NVFP4",
    scope: str = "mlp_only",
    episodes_dir: Path | None = None,
    max_shard_gb: float = 10.0,
) -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    include_input_scale = algo == "NVFP4"
    act_amax = calibrate_input_amax(model_dir, episodes_dir) if include_input_scale else {}

    reader = ShardedSafeReader(model_dir)
    all_keys = set(reader.keys())
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = cfg["text_config"]["num_hidden_layers"]

    if scope == "mlp_only":
        # Recommended for hybrid GDN VLA: quantize 67% stateless SwiGLU MLP weights to NVFP4 while
        # keeping recurrent Gated DeltaNet (linear_attn) & Self-Attention lossless to prevent rollout drift.
        sibling_groups = [
            ("mlp.gate_proj", "mlp.up_proj"),
            ("mlp.down_proj",),
        ]
    else:
        sibling_groups = [
            ("mlp.gate_proj", "mlp.up_proj"),
            ("mlp.down_proj",),
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
            ("self_attn.o_proj",),
            ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
            ("linear_attn.out_proj",),
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(model_dir):
        if fn.endswith(".safetensors") or fn in ("config.json", "hf_quant_config.json") or fn.endswith(".index.json"):
            continue
        src = model_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)

    pcfg_path = out_dir / "processor_config.json"
    if pcfg_path.is_file():
        pcfg = json.loads(pcfg_path.read_text(encoding="utf-8"))
        pcfg["image_processor_type"] = "Qwen2VLImageProcessorFast"
        pcfg_path.write_text(json.dumps(pcfg, indent=2), encoding="utf-8")

    shards: list[dict[str, torch.Tensor]] = [{}]
    cur_bytes = 0
    max_bytes = int(max_shard_gb * (1024**3))

    def add_tensor(k: str, t: torch.Tensor) -> None:
        nonlocal cur_bytes
        nbytes = t.numel() * t.element_size()
        if cur_bytes > 0 and cur_bytes + nbytes > max_bytes:
            shards.append({})
            cur_bytes = 0
        shards[-1][k] = t
        cur_bytes += nbytes

    handled: set[str] = set()
    quant_layers = 0
    for li in range(n_layers):
        lpref = f"model.language_model.layers.{li}"
        for grp in sibling_groups:
            present = [s for s in grp if f"{lpref}.{s}.weight" in all_keys]
            if not present:
                continue
            weights = {s: reader.get(f"{lpref}.{s}.weight") for s in present}
            w_amax = max(float(w.abs().amax().item()) for w in weights.values())
            ws2 = max(w_amax / FP4_GLOBAL_DIV, 1e-10)
            in_amax = max((act_amax.get(f"{lpref}.{s}", 1.5) for s in present), default=1.5)
            iscale = max((in_amax * 1.05) / FP4_GLOBAL_DIV, 1e-10)

            for s, w in weights.items():
                wkey = f"{lpref}.{s}.weight"
                base = f"{lpref}.{s}"
                codes, bscales = quantize_nvfp4_tensor(w, ws2, device)
                add_tensor(wkey, codes)
                add_tensor(f"{base}.weight_scale", bscales)
                add_tensor(f"{base}.weight_scale_2", torch.tensor(ws2, dtype=torch.float32))
                if include_input_scale:
                    add_tensor(f"{base}.input_scale", torch.tensor(iscale, dtype=torch.float32))
                handled.add(wkey)
                quant_layers += 1
        if (li + 1) % 8 == 0 or li == n_layers - 1:
            print(f"[NVFP4] Quantized {li+1}/{n_layers} decoder layers...", flush=True)

    for k in sorted(all_keys):
        if k not in handled:
            add_tensor(k, reader.get(k))

    if len(shards) == 1:
        save_file(shards[0], str(out_dir / "model.safetensors"))
    else:
        weight_map = {}
        total_size = 0
        for si, sh in enumerate(shards, 1):
            sfn = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
            save_file(sh, str(out_dir / sfn))
            for k, t in sh.items():
                weight_map[k] = sfn
                total_size += t.numel() * t.element_size()
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

    exclude_modules = [
        "lm_head",
        "model.embed_tokens",
        "language_model.lm_head",
        "language_model.model.embed_tokens",
        "visual*",
        "model.visual*",
        "*in_proj_a*",
        "*in_proj_b*",
        "*in_proj_ba*",
    ]
    if scope == "mlp_only":
        exclude_modules.extend(["*self_attn*", "*linear_attn*"])
    hf_qcfg = {
        "producer": {"name": "modelopt", "version": "0.25.0"},
        "quantization": {
            "quant_algo": algo,
            "kv_cache_quant_algo": None,
            "group_size": 16,
            "exclude_modules": exclude_modules,
        },
    }
    (out_dir / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, indent=2), encoding="utf-8")
    new_cfg = json.loads(json.dumps(cfg))
    new_cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": algo,
        "group_size": 16,
        "exclude_modules": exclude_modules,
    }
    (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    print(
        f"[NVFP4] Exported {algo} ({quant_layers} quantized projections, {len(shards)} shard(s)) "
        f"-> {out_dir} in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Export calibrated NVFP4 checkpoint for RTX 5090D (SM120).")
    p.add_argument("--model", required=True, help="Source BF16 Hugging Face checkpoint directory.")
    p.add_argument("--out", required=True, help="Output quantized checkpoint directory.")
    p.add_argument("--algo", choices=["NVFP4", "W4A16_NVFP4"], default="NVFP4")
    p.add_argument("--scope", choices=["mlp_only", "full_llm"], default="mlp_only")
    p.add_argument("--episodes-dir", default="", help="Optional calibration episodes directory.")
    p.add_argument("--max-shard-gb", type=float, default=12.0)
    args = p.parse_args()
    export_nvfp4(
        Path(args.model),
        Path(args.out),
        algo=args.algo,
        scope=args.scope,
        episodes_dir=Path(args.episodes_dir) if args.episodes_dir else None,
        max_shard_gb=args.max_shard_gb,
    )


if __name__ == "__main__":
    main()
