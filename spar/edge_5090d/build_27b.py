#!/usr/bin/env python3
"""Sharded Qwen3.8-27B edge quantization builder for 24 GB RTX 5090D (SM120).

Features:
  1. Multi-GPU (``device_map="auto"`` across >=3x 24 GB GPUs) activation calibration (``calibrate_amax_27b``).
  2. Streaming shard-by-shard quantization emitting in one pass:
       - ``*_mixed_megakernel`` (~19.6 GiB): ``MLP+lm_head=NVFP4``, ``Attn/GDN=FP8``, ``ViT/embed/in_proj_ba=BF16``
         -> Fits full 64-layer 27B + 170-SM ``sm_120a`` persistent C++ Megakernel on ONE 24 GB RTX 5090D (TP=1).
       - ``*_mixed_nvfp4_fp8``  (~21.3 GiB): ``MLP=NVFP4``, ``Attn/GDN=FP8``, ``lm_head/ViT/embed=BF16`` (TP=2).
       - ``*_full_nvfp4``       (~16.7 GiB): ``MLP+Attn+GDN+lm_head=NVFP4`` (TP=1).
       - ``*_mlp_nvfp4``        (~28.1 GiB): ``MLP-Only NVFP4`` + BF16 Attn/GDN (high-accuracy TP=2).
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
import torch.nn as nn
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from spar.edge_5090d.export_nvfp4 import (
    E4M3_MAX,
    FP4_GLOBAL_DIV,
    quantize_nvfp4_tensor,
)


class ShardedReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            self.key_to_file = {k: model_dir / v for k, v in wmap.items()}
        else:
            st = model_dir / "model.safetensors"
            with safe_open(str(st), framework="pt", device="cpu") as f:
                self.key_to_file = {k: st for k in f.keys()}
        self._handles: dict[Path, Any] = {}

    def keys(self) -> list[str]:
        return list(self.key_to_file.keys())

    def get(self, key: str) -> torch.Tensor:
        fp = self.key_to_file[key]
        h = self._handles.get(fp)
        if h is None:
            h = safe_open(str(fp), framework="pt", device="cpu")
            self._handles[fp] = h
        t = h.get_tensor(key)
        if t.dtype == torch.float32 and (key.endswith(".weight") or "embed_tokens" in key or "visual" in key):
            if "A_log" not in key and "norm" not in key:
                t = t.to(torch.bfloat16)
        return t


def calibrate_amax_27b(model_dir: Path, episodes_dir: Path | None, cache_json: Path) -> dict[str, float]:
    if cache_json.is_file():
        print(f"[CAL] Loading cached 27B activation amax from {cache_json}", flush=True)
        return json.loads(cache_json.read_text(encoding="utf-8"))

    from transformers import AutoModelForImageTextToText, AutoProcessor

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 3, f"Need >=3 24GB GPUs visible for 27B BF16 calibration, got {n_gpus}"
    max_mem = {i: "21GiB" for i in range(min(n_gpus, 3))}
    for i in range(3, n_gpus):
        max_mem[i] = "0GiB"

    print(f"[CAL] Loading 27B across 3 GPUs ({max_mem}) for activation calibration...", flush=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_mem,
        trust_remote_code=True,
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
        if isinstance(mod, nn.Linear) and (
            name.startswith("model.language_model.layers.") or name == "lm_head"
        ):
            hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    first_dev = next(model.parameters()).device
    with torch.inference_mode():
        if episodes_dir is not None and (episodes_dir / "episodes.json").is_file():
            eps = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
            for ep in eps:
                for ti in (1, 3):
                    if ti + 1 >= len(ep["messages"]):
                        continue
                    conv = [ep["messages"][0]]
                    u_blks, imgs = [], []
                    for b in ep["messages"][ti]["content"]:
                        if b["type"] == "image":
                            im = Image.open(episodes_dir / b["image"]).convert("RGB")
                            imgs.append(im)
                            u_blks.append({"type": "image", "image": im})
                        else:
                            u_blks.append(b)
                    conv.append({"role": "user", "content": u_blks})
                    conv.append(ep["messages"][ti + 1])
                    txt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
                    inputs = processor(text=[txt], images=imgs, return_tensors="pt").to(first_dev)
                    model(**inputs)
        else:
            print("[CAL] No calibration episodes provided; using synthetic multimodal forward pass...", flush=True)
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
            inputs = processor(text=[txt], images=[im], return_tensors="pt").to(first_dev)
            model(**inputs)

    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(act_amax, indent=2), encoding="utf-8")
    print(f"[CAL] Saved {len(act_amax)} layer amax entries -> {cache_json}", flush=True)
    return act_amax


def save_sharded(
    out_dir: Path,
    model_dir: Path,
    cfg: dict,
    hf_qcfg: dict,
    tensor_iter,
    max_shard_gb: float = 9.5,
    keep_mtp: bool = False,
) -> float:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(model_dir):
        if (
            fn in ("model.safetensors", "config.json", "hf_quant_config.json")
            or fn.endswith(".safetensors")
            or fn.endswith(".index.json")
        ):
            continue
        src = model_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)
            if fn == "processor_config.json":
                pc = json.loads((out_dir / fn).read_text(encoding="utf-8"))
                sz = pc.get("image_processor", {}).get("size", {})
                if sz.get("longest_edge", 0) > 2097152:
                    sz["longest_edge"] = 1048576
                    (out_dir / fn).write_text(json.dumps(pc, indent=2), encoding="utf-8")

    max_bytes = int(max_shard_gb * (1024**3))
    shards: list[dict[str, torch.Tensor]] = [{}]
    cur_bytes = 0
    for k, t in tensor_iter:
        if k.startswith("mtp.") and not keep_mtp:
            continue
        nbytes = t.numel() * t.element_size()
        if cur_bytes > 0 and cur_bytes + nbytes > max_bytes:
            shards.append({})
            cur_bytes = 0
        shards[-1][k] = t
        cur_bytes += nbytes

    total_bytes = 0
    if len(shards) == 1:
        save_file(shards[0], str(out_dir / "model.safetensors"))
        total_bytes = sum(t.numel() * t.element_size() for t in shards[0].values())
    else:
        wmap = {}
        for si, sh in enumerate(shards, 1):
            sfn = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
            save_file(sh, str(out_dir / sfn))
            for k, t in sh.items():
                wmap[k] = sfn
                total_bytes += t.numel() * t.element_size()
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": wmap}, indent=2),
            encoding="utf-8",
        )

    (out_dir / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return total_bytes / (1024**3)


def export_all_27b_variants(
    model_dir: Path,
    episodes_dir: Path | None,
    amax_json: Path,
    out_root: Path,
    prefix: str,
    variants: set[str],
) -> None:
    t0 = time.time()
    act_amax = calibrate_amax_27b(model_dir, episodes_dir, amax_json)
    reader = ShardedReader(model_dir)
    all_keys = reader.keys()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg_nomtp = json.loads(json.dumps(cfg))
    cfg_nomtp["text_config"].pop("mtp_num_hidden_layers", None)

    n_layers = cfg["text_config"]["num_hidden_layers"]
    ltypes = cfg["text_config"]["layer_types"]
    device = torch.device("cuda:0")

    mlp_groups = [("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)]
    attn_gdn_groups = [
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("self_attn.o_proj",),
        ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        ("linear_attn.out_proj",),
    ]

    need_fp8_ag = bool(variants & {"megakernel", "mixed", "mixed_mtp"})
    need_fp4_ag = "full_nvfp4" in variants
    need_bf16_ag = "mlp_nvfp4" in variants

    mlp_fp4: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}
    ag_fp8: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}
    ag_fp4: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}
    ag_bf16: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}
    other_layer: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}

    for li in range(n_layers):
        lpref = f"model.language_model.layers.{li}"
        handled_subs: set[str] = set()
        for grp in mlp_groups:
            present = [s for s in grp if f"{lpref}.{s}.weight" in reader.key_to_file]
            if not present:
                continue
            ws = {s: reader.get(f"{lpref}.{s}.weight") for s in present}
            w_amax = max(float(w.abs().amax().item()) for w in ws.values())
            ws2 = max(w_amax / FP4_GLOBAL_DIV, 1e-10)
            in_amax = max((act_amax.get(f"{lpref}.{s}", 2.0) for s in present), default=2.0)
            iscale = max((in_amax * 1.05) / FP4_GLOBAL_DIV, 1e-10)
            for s, w in ws.items():
                codes, bscales = quantize_nvfp4_tensor(w, ws2, device)
                mlp_fp4[li][f"{s}.weight"] = codes
                mlp_fp4[li][f"{s}.weight_scale"] = bscales
                mlp_fp4[li][f"{s}.weight_scale_2"] = torch.tensor(ws2, dtype=torch.float32)
                mlp_fp4[li][f"{s}.input_scale"] = torch.tensor(iscale, dtype=torch.float32)
                handled_subs.add(f"{s}.weight")

        for grp in attn_gdn_groups:
            present = [s for s in grp if f"{lpref}.{s}.weight" in reader.key_to_file]
            if not present:
                continue
            ws = {s: reader.get(f"{lpref}.{s}.weight") for s in present}
            w_amax = max(float(w.abs().amax().item()) for w in ws.values())
            in_amax = max((act_amax.get(f"{lpref}.{s}", 2.0) for s in present), default=2.0)
            if need_fp8_ag:
                wscale = max(w_amax / E4M3_MAX, 1e-10)
                iscale8 = max((in_amax * 1.05) / E4M3_MAX, 1e-10)
                for s, w in ws.items():
                    wq = (
                        (w.to(device=device, dtype=torch.float32) / wscale)
                        .clamp(-E4M3_MAX, E4M3_MAX)
                        .to(torch.float8_e4m3fn)
                        .cpu()
                    )
                    ag_fp8[li][f"{s}.weight"] = wq
                    ag_fp8[li][f"{s}.weight_scale"] = torch.tensor(wscale, dtype=torch.float32)
                    ag_fp8[li][f"{s}.input_scale"] = torch.tensor(iscale8, dtype=torch.float32)
            if need_fp4_ag:
                ws2 = max(w_amax / FP4_GLOBAL_DIV, 1e-10)
                iscale4 = max((in_amax * 1.05) / FP4_GLOBAL_DIV, 1e-10)
                for s, w in ws.items():
                    codes, bscales = quantize_nvfp4_tensor(w, ws2, device)
                    ag_fp4[li][f"{s}.weight"] = codes
                    ag_fp4[li][f"{s}.weight_scale"] = bscales
                    ag_fp4[li][f"{s}.weight_scale_2"] = torch.tensor(ws2, dtype=torch.float32)
                    ag_fp4[li][f"{s}.input_scale"] = torch.tensor(iscale4, dtype=torch.float32)
            if need_bf16_ag:
                for s, w in ws.items():
                    ag_bf16[li][f"{s}.weight"] = w
            for s in present:
                handled_subs.add(f"{s}.weight")

        pdot = f"{lpref}."
        for k in all_keys:
            if k.startswith(pdot):
                sub = k[len(pdot) :]
                if sub not in handled_subs:
                    other_layer[li][sub] = reader.get(k)

        if (li + 1) % 16 == 0 or li == n_layers - 1:
            print(f"[27B] Quantized {li+1}/{n_layers} decoder layers ({time.time() - t0:.1f}s)...", flush=True)

    non_layers: dict[str, torch.Tensor] = {}
    mtp_tensors: dict[str, torch.Tensor] = {}
    for k in all_keys:
        if k.startswith("mtp."):
            if "mixed_mtp" in variants:
                mtp_tensors[k] = reader.get(k)
        elif not k.startswith("model.language_model.layers."):
            non_layers[k] = reader.get(k)

    base_exclude = [
        "model.embed_tokens",
        "language_model.model.embed_tokens",
        "visual*",
        "model.visual*",
        "*in_proj_a*",
        "*in_proj_b*",
        "*in_proj_ba*",
        "*mtp*",
    ]

    for is_mk, has_mtp, vtag in ((True, False, "megakernel"), (False, False, "mixed"), (False, True, "mixed_mtp")):
        if vtag not in variants:
            continue
        if has_mtp and not mtp_tensors:
            continue
        nl_sd = dict(non_layers)
        if has_mtp:
            nl_sd.update(mtp_tensors)
        qlayers = {}
        if is_mk:
            lm_w = non_layers["lm_head.weight"]
            lm_ws2 = max(float(lm_w.abs().amax().item()) / FP4_GLOBAL_DIV, 1e-10)
            lm_iscale = max((act_amax.get("lm_head", 35.0) * 1.05) / FP4_GLOBAL_DIV, 1e-10)
            lm_c, lm_s = quantize_nvfp4_tensor(lm_w, lm_ws2, device)
            nl_sd["lm_head.weight"] = lm_c
            nl_sd["lm_head.weight_scale"] = lm_s
            nl_sd["lm_head.weight_scale_2"] = torch.tensor(lm_ws2, dtype=torch.float32)
            nl_sd["lm_head.input_scale"] = torch.tensor(lm_iscale, dtype=torch.float32)
            qlayers["lm_head"] = {"quant_algo": "NVFP4", "group_size": 16}
            qlayers["language_model.lm_head"] = {"quant_algo": "NVFP4", "group_size": 16}
            excl = list(base_exclude)
            out_name = f"{prefix}_mixed_megakernel"
        else:
            excl = ["lm_head", "language_model.lm_head", *base_exclude]
            out_name = f"{prefix}_mixed_mtp" if has_mtp else f"{prefix}_mixed_nvfp4_fp8"

        for li in range(n_layers):
            npref = f"model.language_model.layers.{li}"
            vpref = f"language_model.model.layers.{li}"
            for s in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                qlayers[f"{npref}.{s}"] = {"quant_algo": "NVFP4", "group_size": 16}
                qlayers[f"{vpref}.{s}"] = {"quant_algo": "NVFP4", "group_size": 16}
            qlayers[f"{vpref}.mlp.gate_up_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
            if ltypes[li] == "full_attention":
                for s in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
                    qlayers[f"{npref}.{s}"] = {"quant_algo": "FP8"}
                    qlayers[f"{vpref}.{s}"] = {"quant_algo": "FP8"}
                qlayers[f"{vpref}.self_attn.qkv_proj"] = {"quant_algo": "FP8"}
            else:
                for s in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
                    qlayers[f"{npref}.{s}"] = {"quant_algo": "FP8"}
                    qlayers[f"{vpref}.{s}"] = {"quant_algo": "FP8"}
                qlayers[f"{vpref}.linear_attn.in_proj_qkvz"] = {"quant_algo": "FP8"}

        def _gen_mixed(nl=nl_sd):
            for k, v in nl.items():
                yield k, v
            for li in range(n_layers):
                p = f"model.language_model.layers.{li}"
                for d in (mlp_fp4[li], ag_fp8[li], other_layer[li]):
                    for sub, t in d.items():
                        yield f"{p}.{sub}", t

        hf_q = {
            "producer": {"name": "modelopt", "version": "0.25.0"},
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": excl,
                "quantized_layers": qlayers,
            },
        }
        c = json.loads(json.dumps(cfg if has_mtp else cfg_nomtp))
        c["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "exclude_modules": excl,
            "quantized_layers": qlayers,
        }
        gib = save_sharded(out_root / out_name, model_dir, c, hf_q, _gen_mixed(), keep_mtp=has_mtp)
        print(f"[27B] Exported {out_name} ({gib:.2f} GiB) in {time.time() - t0:.1f}s", flush=True)

    for is_full, vtag in ((True, "full_nvfp4"), (False, "mlp_nvfp4")):
        if vtag not in variants:
            continue
        nl_fp4 = dict(non_layers)
        if is_full:
            lm_w = non_layers["lm_head.weight"]
            lm_ws2 = max(float(lm_w.abs().amax().item()) / FP4_GLOBAL_DIV, 1e-10)
            lm_iscale = max((act_amax.get("lm_head", 35.0) * 1.05) / FP4_GLOBAL_DIV, 1e-10)
            lm_c, lm_s = quantize_nvfp4_tensor(lm_w, lm_ws2, device)
            nl_fp4["lm_head.weight"] = lm_c
            nl_fp4["lm_head.weight_scale"] = lm_s
            nl_fp4["lm_head.weight_scale_2"] = torch.tensor(lm_ws2, dtype=torch.float32)
            nl_fp4["lm_head.input_scale"] = torch.tensor(lm_iscale, dtype=torch.float32)
            excl = list(base_exclude)
        else:
            excl = ["lm_head", "language_model.lm_head", *base_exclude, "*self_attn*", "*linear_attn*"]
        out_name = f"{prefix}_{vtag}"

        def _gen_fp4(full=is_full, nl=nl_fp4):
            for k, v in nl.items():
                yield k, v
            for li in range(n_layers):
                p = f"model.language_model.layers.{li}"
                ag_src = ag_fp4[li] if full else ag_bf16[li]
                for d in (mlp_fp4[li], ag_src, other_layer[li]):
                    for sub, t in d.items():
                        yield f"{p}.{sub}", t

        hf_q = {
            "producer": {"name": "modelopt", "version": "0.25.0"},
            "quantization": {
                "quant_algo": "NVFP4",
                "kv_cache_quant_algo": None,
                "group_size": 16,
                "exclude_modules": excl,
            },
        }
        c = json.loads(json.dumps(cfg_nomtp))
        c["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": excl,
        }
        gib = save_sharded(out_root / out_name, model_dir, c, hf_q, _gen_fp4())
        print(f"[27B] Exported {out_name} ({gib:.2f} GiB) in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build sharded quantized Qwen3.8-27B checkpoints for RTX 5090D.")
    p.add_argument("--model", required=True, help="Source BF16 27B checkpoint directory.")
    p.add_argument("--episodes-dir", default="", help="Optional calibration episodes directory.")
    p.add_argument("--amax-json", required=True, help="Cache path for activation amax calibration JSON.")
    p.add_argument("--out-root", required=True, help="Output root directory.")
    p.add_argument("--prefix", default="qwen38_27b")
    p.add_argument("--variants", default="megakernel,mixed,mixed_mtp,full_nvfp4,mlp_nvfp4")
    args = p.parse_args()
    export_all_27b_variants(
        Path(args.model),
        Path(args.episodes_dir) if args.episodes_dir else None,
        Path(args.amax_json),
        Path(args.out_root),
        args.prefix,
        {v.strip() for v in args.variants.split(",") if v.strip()},
    )


if __name__ == "__main__":
    main()
