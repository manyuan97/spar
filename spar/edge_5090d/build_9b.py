#!/usr/bin/env python3
"""Qwen3.5-9B edge quantization, MTP distillation, and depth-pruning builder for RTX 5090D (SM120).

Modes:
  1. ``mixed``       : Exports calibrated ModelOpt MIXED_PRECISION checkpoints:
                       - ``*_mixed_nvfp4_fp8``: MLP=NVFP4(W4A4), Attn/GDN=FP8(W8A8), lm_head/ViT/in_proj_ba=BF16
                       - ``*_mixed_megakernel``: MLP+lm_head=NVFP4(W4A4), Attn/GDN=FP8(W8A8), ViT/embed=BF16
                         (exact layout consumed by the 9B SM120 170-SM persistent C++ Megakernel)
                       - Optional LLM-only depth-pruned variants (``30L_27V``, ``28L_27V``) keeping all 27 ViT blocks.
  2. ``train_mtp``   : Distills the 1-layer ``Qwen3_5MTP`` head (``mtp.*``) with 3-step unrolled lookahead
                       KL + CE loss on multimodal robot action trajectories (frozen target backbone).
  3. ``attach_mtp``  : Zero-copy attaches a trained BF16 ``mtp.*`` shard onto any BF16 or MIXED_PRECISION checkpoint.
  4. ``heal_pruned`` : Fast logit-KL + hidden-MSE distillation healing of LLM-only pruned students
                       (keeping all 27 ViT blocks, embeddings, and lm_head frozen).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from spar.edge_5090d.export_nvfp4 import (
    E4M3_MAX,
    FP4_GLOBAL_DIV,
    ShardedSafeReader,
    quantize_nvfp4_tensor,
)


def calibrate_amax(model_dir: Path, episodes_dir: Path | None) -> dict[str, float]:
    """Collect per-linear input activation maxima over multimodal robot episodes (or synthetic fallback)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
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

    with torch.inference_mode():
        if episodes_dir is not None and (episodes_dir / "episodes.json").is_file():
            eps = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
            for ep in eps:
                for ti in (1, 3, 5):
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
                    if not imgs:
                        continue
                    conv.append({"role": "user", "content": u_blks})
                    conv.append(ep["messages"][ti + 1])
                    txt = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
                    inputs = processor(text=[txt], images=imgs, return_tensors="pt").to("cuda:0")
                    model(**inputs)
        else:
            print("[MIXED] No calibration episodes provided; using synthetic multimodal forward pass...", flush=True)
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
            inputs = processor(text=[txt], images=[im], return_tensors="pt").to("cuda:0")
            model(**inputs)

    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return act_amax


def run_export_mixed_and_pruned(
    model_dir: Path,
    episodes_dir: Path | None,
    bi_json: Path | None,
    out_root: Path,
    emit_pruned: bool = True,
) -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    act_amax = calibrate_amax(model_dir, episodes_dir)

    reader = ShardedSafeReader(model_dir)
    sd = {k: reader.get(k) for k in reader.keys()}
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = cfg["text_config"]["num_hidden_layers"]
    ltypes = cfg["text_config"]["layer_types"]

    nvfp4_groups = [("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",)]
    fp8_groups = [
        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
        ("self_attn.o_proj",),
        ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        ("linear_attn.out_proj",),
    ]

    layer_tensors: dict[int, dict[str, torch.Tensor]] = {i: {} for i in range(n_layers)}
    layer_qmeta: dict[int, dict[str, dict]] = {i: {} for i in range(n_layers)}

    for li in range(n_layers):
        lpref = f"model.language_model.layers.{li}"
        for grp in nvfp4_groups:
            present = [s for s in grp if f"{lpref}.{s}.weight" in sd]
            if not present:
                continue
            w_amax = max(float(sd[f"{lpref}.{s}.weight"].abs().amax().item()) for s in present)
            ws2 = max(w_amax / FP4_GLOBAL_DIV, 1e-10)
            in_amax = max((act_amax.get(f"{lpref}.{s}", 1.5) for s in present), default=1.5)
            iscale = max((in_amax * 1.05) / FP4_GLOBAL_DIV, 1e-10)
            for s in present:
                codes, bscales = quantize_nvfp4_tensor(sd[f"{lpref}.{s}.weight"], ws2, device)
                layer_tensors[li][f"{s}.weight"] = codes
                layer_tensors[li][f"{s}.weight_scale"] = bscales
                layer_tensors[li][f"{s}.weight_scale_2"] = torch.tensor(ws2, dtype=torch.float32)
                layer_tensors[li][f"{s}.input_scale"] = torch.tensor(iscale, dtype=torch.float32)
                layer_qmeta[li][s] = {"quant_algo": "NVFP4", "group_size": 16}

        for grp in fp8_groups:
            present = [s for s in grp if f"{lpref}.{s}.weight" in sd]
            if not present:
                continue
            w_amax = max(float(sd[f"{lpref}.{s}.weight"].abs().amax().item()) for s in present)
            wscale = max(w_amax / E4M3_MAX, 1e-10)
            in_amax = max((act_amax.get(f"{lpref}.{s}", 1.5) for s in present), default=1.5)
            iscale = max((in_amax * 1.05) / E4M3_MAX, 1e-10)
            for s in present:
                wf = sd[f"{lpref}.{s}.weight"].to(device=device, dtype=torch.float32)
                wq = (wf / wscale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).cpu()
                layer_tensors[li][f"{s}.weight"] = wq
                layer_tensors[li][f"{s}.weight_scale"] = torch.tensor(wscale, dtype=torch.float32)
                layer_tensors[li][f"{s}.input_scale"] = torch.tensor(iscale, dtype=torch.float32)
                layer_qmeta[li][s] = {"quant_algo": "FP8"}

        prefix_dot = f"{lpref}."
        for k, v in sd.items():
            if k.startswith(prefix_dot):
                sub = k[len(prefix_dot) :]
                if sub not in layer_tensors[li]:
                    layer_tensors[li][sub] = v

    # Prepare NVFP4 lm_head for the SM120 persistent C++ Megakernel
    lm_w = sd["lm_head.weight"]
    lm_ws2 = max(float(lm_w.abs().amax().item()) / FP4_GLOBAL_DIV, 1e-10)
    lm_in_amax = act_amax.get("lm_head", 20.0)
    lm_iscale = max((lm_in_amax * 1.05) / FP4_GLOBAL_DIV, 1e-10)
    lm_codes, lm_bscales = quantize_nvfp4_tensor(lm_w, lm_ws2, device)

    non_layer_sd_bf16_lm = {k: v for k, v in sd.items() if not k.startswith("model.language_model.layers.")}
    non_layer_sd_fp4_lm = dict(non_layer_sd_bf16_lm)
    non_layer_sd_fp4_lm["lm_head.weight"] = lm_codes
    non_layer_sd_fp4_lm["lm_head.weight_scale"] = lm_bscales
    non_layer_sd_fp4_lm["lm_head.weight_scale_2"] = torch.tensor(lm_ws2, dtype=torch.float32)
    non_layer_sd_fp4_lm["lm_head.input_scale"] = torch.tensor(lm_iscale, dtype=torch.float32)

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
    exclude_bf16_lm = ["lm_head", "language_model.lm_head", *base_exclude]
    exclude_fp4_lm = list(base_exclude)

    def write_variant(name: str, drop_llm: set[int], quant_lm_head: bool) -> None:
        out_dir = out_root / name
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

        keep_llm = [i for i in range(n_layers) if i not in drop_llm]
        out_sd = dict(non_layer_sd_fp4_lm if quant_lm_head else non_layer_sd_bf16_lm)
        qlayers = {}
        if quant_lm_head:
            qlayers["lm_head"] = {"quant_algo": "NVFP4", "group_size": 16}
            qlayers["language_model.lm_head"] = {"quant_algo": "NVFP4", "group_size": 16}
        for new_i, old_i in enumerate(keep_llm):
            npref = f"model.language_model.layers.{new_i}"
            vpref = f"language_model.model.layers.{new_i}"
            for sub, t in layer_tensors[old_i].items():
                out_sd[f"{npref}.{sub}"] = t
            for sub, meta in layer_qmeta[old_i].items():
                qlayers[f"{npref}.{sub}"] = meta
                qlayers[f"{vpref}.{sub}"] = meta
            qlayers[f"{vpref}.mlp.gate_up_proj"] = {"quant_algo": "NVFP4", "group_size": 16}
            if ltypes[old_i] == "full_attention":
                qlayers[f"{vpref}.self_attn.qkv_proj"] = {"quant_algo": "FP8"}
            else:
                qlayers[f"{vpref}.linear_attn.in_proj_qkvz"] = {"quant_algo": "FP8"}

        excl = exclude_fp4_lm if quant_lm_head else exclude_bf16_lm
        hf_qcfg = {
            "producer": {"name": "modelopt", "version": "0.25.0"},
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": excl,
                "quantized_layers": qlayers,
            },
        }
        (out_dir / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, indent=2), encoding="utf-8")
        new_cfg = json.loads(json.dumps(cfg))
        new_cfg["text_config"]["num_hidden_layers"] = len(keep_llm)
        new_cfg["text_config"]["layer_types"] = [ltypes[i] for i in keep_llm]
        new_cfg["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "exclude_modules": excl,
            "quantized_layers": qlayers,
        }
        (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
        save_file(out_sd, str(out_dir / "model.safetensors"))
        sz_gb = (out_dir / "model.safetensors").stat().st_size / (1024**3)
        print(
            f"[MIXED] Exported {name} (LLM={len(keep_llm)}L, ViT=27V, fp4_lm={quant_lm_head}, {sz_gb:.2f} GiB) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

    write_variant(f"{model_dir.name}_mixed_nvfp4_fp8", set(), quant_lm_head=False)
    write_variant(f"{model_dir.name}_mixed_megakernel", set(), quant_lm_head=True)

    if emit_pruned and bi_json is not None and bi_json.is_file():
        bi_data = json.loads(bi_json.read_text(encoding="utf-8"))
        llm_scores = bi_data["llm_bi_scores"]
        cands = sorted((llm_scores[i], i) for i in range(4, n_layers - 2) if ltypes[i] == "linear_attention")
        drop_2 = {i for _, i in cands[:2]}
        drop_4 = {i for _, i in cands[:4]}
        write_variant(f"{model_dir.name}_prune30L_27V_mixed", drop_2, quant_lm_head=False)
        write_variant(f"{model_dir.name}_prune30L_27V_megakernel", drop_2, quant_lm_head=True)
        write_variant(f"{model_dir.name}_prune28L_27V_mixed", drop_4, quant_lm_head=False)


class StandaloneQwen35MTP(nn.Module):
    """Exact PyTorch match to vLLM's ``Qwen3_5MultiTokenPredictor`` for domain distillation."""

    def __init__(self, text_cfg, mtp_sd: dict[str, torch.Tensor]) -> None:
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        full_attn_idx = text_cfg.layer_types.index("full_attention")
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        self.fc = nn.Linear(text_cfg.hidden_size * 2, text_cfg.hidden_size, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(text_cfg, layer_idx=full_attn_idx)])
        self.norm = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)

        clean_sd = {k[len("mtp.") :]: v for k, v in mtp_sd.items() if k.startswith("mtp.")}
        missing, unexpected = self.load_state_dict(clean_sd, strict=True)
        assert not missing and not unexpected

    def forward_step(
        self,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        causal_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        e = self.pre_fc_norm_embedding(embeds)
        h = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(torch.cat([e, h], dim=-1))
        x = self.layers[0](hidden_states=x, position_embeddings=position_embeddings, attention_mask=causal_mask)
        return self.norm(x)


def attach_mtp_to_model(base_model_dir: Path, mtp_safetensors: Path, out_dir: Path) -> None:
    """Zero-copy attaches a trained BF16 ``mtp.*`` shard onto any BF16 or MIXED_PRECISION model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(base_model_dir):
        if fn in ("model.safetensors", "config.json") or fn.endswith(".index.json"):
            continue
        src = base_model_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)

    base_st = out_dir / "model-00001-of-00002.safetensors"
    if base_st.exists() or base_st.is_symlink():
        base_st.unlink()
    os.symlink(str((base_model_dir / "model.safetensors").resolve()), str(base_st))

    mtp_st = out_dir / "model-00002-of-00002.safetensors"
    shutil.copy2(mtp_safetensors, mtp_st)

    wmap = {}
    with safe_open(str(base_model_dir / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            wmap[k] = "model-00001-of-00002.safetensors"
    with safe_open(str(mtp_st), framework="pt") as f:
        for k in f.keys():
            wmap[k] = "model-00002-of-00002.safetensors"
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2), encoding="utf-8"
    )

    cfg = json.loads((base_model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["mtp_num_hidden_layers"] = 1
    cfg["text_config"]["mtp_num_hidden_layers"] = 1
    if "quantization_config" in cfg and "exclude_modules" in cfg["quantization_config"]:
        if "*mtp*" not in cfg["quantization_config"]["exclude_modules"]:
            cfg["quantization_config"]["exclude_modules"].append("*mtp*")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    hf_qp = out_dir / "hf_quant_config.json"
    if hf_qp.is_file():
        hq = json.loads(hf_qp.read_text(encoding="utf-8"))
        excl = hq.get("quantization", {}).get("exclude_modules", [])
        if "*mtp*" not in excl:
            excl.append("*mtp*")
        hf_qp.write_text(json.dumps(hq, indent=2), encoding="utf-8")
    print(f"[MTP] Attached {mtp_safetensors.name} -> {out_dir}", flush=True)


def run_train_mtp(
    model_dir: Path,
    mtp_init_path: Path,
    rich_actions_json: Path | None,
    episodes_dir: Path,
    out_dir: Path | None,
    mtp_save_path: Path,
    steps: int = 280,
) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    print(f"[MTP] Loading frozen backbone {model_dir} to extract action hidden states...", flush=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    eps = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
    rich_actions = (
        json.loads(rich_actions_json.read_text(encoding="utf-8"))
        if rich_actions_json is not None and rich_actions_json.is_file()
        else []
    )

    samples: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    rng_data = random.Random(123)
    with torch.inference_mode():
        for ep in eps:
            sys_msg = ep["messages"][0]
            turns = list(range(1, len(ep["messages"]), 2))
            for ti in turns:
                u_blks, imgs = [], []
                for b in ep["messages"][ti]["content"]:
                    if b["type"] == "image":
                        im = Image.open(episodes_dir / b["image"]).convert("RGB")
                        imgs.append(im)
                        u_blks.append({"type": "image", "image": im})
                    else:
                        u_blks.append(b)
                if not imgs:
                    continue
                ans_txt = ep["messages"][ti + 1]["content"]
                variants = [ans_txt]
                if ep.get("source") == "libero" and rich_actions:
                    variants.extend(rng_data.sample(rich_actions, k=min(8, len(rich_actions))))
                else:
                    def _jit(m):
                        v = float(m.group(0))
                        nv = round(v + rng_data.uniform(-0.18, 0.18), 3)
                        return f"{nv}"

                    variants.append(re.sub(r"-?\d+\.\d+", _jit, ans_txt))
                    variants.append(re.sub(r"-?\d+\.\d+", _jit, ans_txt))

                prompt_conv = [sys_msg, {"role": "user", "content": u_blks}]
                prompt_str = processor.apply_chat_template(
                    prompt_conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                prompt_inputs = processor(text=[prompt_str], images=imgs, return_tensors="pt")
                ans_start = prompt_inputs["input_ids"].shape[1]

                for v_txt in variants:
                    full_str = prompt_str + v_txt + "<|im_end|>\n"
                    inputs = processor(text=[full_str], images=imgs, return_tensors="pt").to("cuda:0")
                    out = model.model(**inputs)
                    h_last = out.last_hidden_state.detach().cpu()
                    ids = inputs["input_ids"].detach().cpu()
                    keep0 = max(0, ans_start - 192)
                    samples.append((h_last[:, keep0:], ids[:, keep0:], ans_start - keep0))

    print(
        f"[MTP] Extracted {len(samples)} multimodal action hidden-state trajectories in {time.time() - t0:.1f}s",
        flush=True,
    )

    text_cfg = model.config.text_config
    embed_tokens = model.model.language_model.embed_tokens
    lm_head = model.lm_head
    rotary_emb = model.model.language_model.rotary_emb

    mtp_sd = load_file(str(mtp_init_path), device="cpu")
    mtp = StandaloneQwen35MTP(text_cfg, mtp_sd).to(device="cuda:0", dtype=torch.bfloat16)
    mtp.train()

    del model.model.visual
    del model.model.language_model.layers
    torch.cuda.empty_cache()

    opt = torch.optim.AdamW(mtp.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    t_tr = time.time()
    rng = random.Random(42)
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = [samples[rng.randrange(len(samples))] for _ in range(min(4, len(samples)))]
        loss_sum = torch.tensor(0.0, device="cuda:0")

        for h_cpu, ids_cpu, a_start in batch:
            h = h_cpu.to("cuda:0", dtype=torch.bfloat16)
            ids = ids_cpu.to("cuda:0")
            L = ids.shape[1]
            if L < a_start + 8:
                continue

            L1 = L - 1
            pos_1d = torch.arange(L1, device="cuda:0").view(1, 1, L1).expand(3, 1, L1)
            cos1, sin1 = rotary_emb(h[:, :L1], pos_1d)
            mask1 = torch.triu(
                torch.full((1, 1, L1, L1), float("-inf"), device="cuda:0", dtype=torch.bfloat16), diagonal=1
            )

            with torch.no_grad():
                emb1 = embed_tokens(ids[:, 1:])
                tgt_logits_all = lm_head(h[:, 1:]).float()

            s0 = max(0, a_start - 2)
            # Lookahead k=1
            h_mtp1 = mtp.forward_step(emb1, h[:, :-1], (cos1, sin1), mask1)
            pred_logits1 = lm_head(h_mtp1[:, s0:-1]).float()
            tgt_ids1 = ids[:, s0 + 2 :]
            t_log1 = tgt_logits_all[:, s0:-1]
            ce1 = F.cross_entropy(pred_logits1.reshape(-1, pred_logits1.size(-1)), tgt_ids1.reshape(-1))
            kl1 = F.kl_div(F.log_softmax(pred_logits1, dim=-1), F.softmax(t_log1, dim=-1), reduction="batchmean")

            # Lookahead k=2
            L2 = L - 2
            cos2, sin2 = cos1[:, :L2, :], sin1[:, :L2, :]
            mask2 = mask1[:, :, :L2, :L2]
            with torch.no_grad():
                emb2 = embed_tokens(ids[:, 2:])
            h_mtp2 = mtp.forward_step(emb2, h_mtp1[:, :-1], (cos2, sin2), mask2)
            pred_logits2 = lm_head(h_mtp2[:, s0:-1]).float()
            tgt_ids2 = ids[:, s0 + 3 :]
            t_log2 = tgt_logits_all[:, s0 + 1 : -1]
            ce2 = F.cross_entropy(pred_logits2.reshape(-1, pred_logits2.size(-1)), tgt_ids2.reshape(-1))
            kl2 = F.kl_div(F.log_softmax(pred_logits2, dim=-1), F.softmax(t_log2, dim=-1), reduction="batchmean")

            # Lookahead k=3
            L3 = L - 3
            cos3, sin3 = cos1[:, :L3, :], sin1[:, :L3, :]
            mask3 = mask1[:, :, :L3, :L3]
            with torch.no_grad():
                emb3 = embed_tokens(ids[:, 3:])
            h_mtp3 = mtp.forward_step(emb3, h_mtp2[:, :-1], (cos3, sin3), mask3)
            pred_logits3 = lm_head(h_mtp3[:, s0:-1]).float()
            tgt_ids3 = ids[:, s0 + 4 :]
            t_log3 = tgt_logits_all[:, s0 + 2 : -1]
            ce3 = F.cross_entropy(pred_logits3.reshape(-1, pred_logits3.size(-1)), tgt_ids3.reshape(-1))
            kl3 = F.kl_div(F.log_softmax(pred_logits3, dim=-1), F.softmax(t_log3, dim=-1), reduction="batchmean")

            loss_sum = (
                loss_sum
                + (0.5 * ce1 + 0.5 * kl1)
                + 0.7 * (0.5 * ce2 + 0.5 * kl2)
                + 0.5 * (0.5 * ce3 + 0.5 * kl3)
            )

        loss = loss_sum / len(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        sched.step()
        if st in (1, 50, 100, 180, steps):
            with torch.no_grad():
                acc1 = (pred_logits1.argmax(-1) == tgt_ids1).float().mean().item() * 100.0
                acc2 = (pred_logits2.argmax(-1) == tgt_ids2).float().mean().item() * 100.0
                acc3 = (pred_logits3.argmax(-1) == tgt_ids3).float().mean().item() * 100.0
            print(
                f"[MTP] step {st:3d}/{steps}: loss={loss.item():.4f} k1={acc1:.1f}% k2={acc2:.1f}% k3={acc3:.1f}%",
                flush=True,
            )

    trained_mtp_sd = {f"mtp.{k}": v.detach().to(torch.bfloat16).cpu() for k, v in mtp.state_dict().items()}
    mtp_save_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(trained_mtp_sd, str(mtp_save_path))
    print(f"[MTP] Saved standalone MTP weights -> {mtp_save_path} (train {time.time() - t_tr:.1f}s)", flush=True)
    if out_dir is not None:
        attach_mtp_to_model(model_dir, mtp_save_path, out_dir)


def run_heal_pruned(
    teacher_dir: Path,
    bi_json: Path,
    episodes_dir: Path,
    rich_actions_json: Path | None,
    out_bf16_dir: Path,
    n_drop_llm: int = 6,
    steps: int = 200,
) -> None:
    """Prunes ``n_drop_llm`` lowest-BI linear_attention layers (keeping all 27 ViT blocks intact)
    and heals the remaining output projections via teacher logit-KL + hidden-MSE distillation.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(teacher_dir, trust_remote_code=True)
    print(f"[HEAL] Extracting teacher representations from {teacher_dir}...", flush=True)
    teacher = AutoModelForImageTextToText.from_pretrained(
        teacher_dir, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    teacher.eval()

    eps = json.loads((episodes_dir / "episodes.json").read_text(encoding="utf-8"))
    rich_actions = (
        json.loads(rich_actions_json.read_text(encoding="utf-8"))
        if rich_actions_json is not None and rich_actions_json.is_file()
        else []
    )
    rng_d = random.Random(7)

    cached_batches = []
    lm_in_cache: dict[str, torch.Tensor] = {}

    def _lm_pre_hook(_mod, _args, kwargs):
        lm_in_cache["inputs_embeds"] = kwargs["inputs_embeds"].detach().cpu()
        lm_in_cache["position_ids"] = kwargs["position_ids"].detach().cpu()

    h_hook = teacher.model.language_model.register_forward_pre_hook(_lm_pre_hook, with_kwargs=True)
    with torch.inference_mode():
        for ep in eps:
            sys_msg = ep["messages"][0]
            for ti in range(1, len(ep["messages"]), 2):
                u_blks, imgs = [], []
                for b in ep["messages"][ti]["content"]:
                    if b["type"] == "image":
                        im = Image.open(episodes_dir / b["image"]).convert("RGB")
                        imgs.append(im)
                        u_blks.append({"type": "image", "image": im})
                    else:
                        u_blks.append(b)
                if not imgs:
                    continue
                ans_txt = ep["messages"][ti + 1]["content"]
                variants = [ans_txt]
                if ep.get("source") == "libero" and rich_actions:
                    variants.extend(rng_d.sample(rich_actions, k=min(8, len(rich_actions))))
                prompt_conv = [sys_msg, {"role": "user", "content": u_blks}]
                prompt_str = processor.apply_chat_template(
                    prompt_conv, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                ans_start = processor(text=[prompt_str], images=imgs, return_tensors="pt")["input_ids"].shape[1]
                for v_txt in variants:
                    full_str = prompt_str + v_txt + "<|im_end|>\n"
                    inp = processor(text=[full_str], images=imgs, return_tensors="pt").to("cuda:0")
                    tout = teacher.model(**inp)
                    cached_batches.append(
                        (
                            lm_in_cache["inputs_embeds"],
                            lm_in_cache["position_ids"],
                            tout.last_hidden_state.detach().cpu(),
                            inp["input_ids"].detach().cpu(),
                            ans_start,
                        )
                    )
    h_hook.remove()
    del teacher
    torch.cuda.empty_cache()
    print(f"[HEAL] Cached {len(cached_batches)} teacher trajectories in {time.time() - t0:.1f}s", flush=True)

    bi_data = json.loads(bi_json.read_text(encoding="utf-8"))
    cfg = json.loads((teacher_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = cfg["text_config"]["num_hidden_layers"]
    ltypes = cfg["text_config"]["layer_types"]
    cands = sorted(
        (bi_data["llm_bi_scores"][i], i) for i in range(4, n_layers - 2) if ltypes[i] == "linear_attention"
    )
    drop_llm = {i for _, i in cands[:n_drop_llm]}
    keep_llm = [i for i in range(n_layers) if i not in drop_llm]
    print(f"[HEAL] Dropping {n_drop_llm} GDN layers {sorted(drop_llm)} -> {len(keep_llm)}L + 27V", flush=True)

    reader = ShardedSafeReader(teacher_dir)
    sd = {k: reader.get(k) for k in reader.keys()}
    new_sd = {k: v for k, v in sd.items() if not k.startswith("model.language_model.layers.")}
    for new_i, old_i in enumerate(keep_llm):
        op = f"model.language_model.layers.{old_i}."
        np_ = f"model.language_model.layers.{new_i}."
        for k, v in sd.items():
            if k.startswith(op):
                new_sd[np_ + k[len(op) :]] = v.clone()
    del sd

    out_bf16_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(teacher_dir):
        if fn in ("model.safetensors", "config.json") or fn.endswith(".safetensors") or fn.endswith(".index.json"):
            continue
        src = teacher_dir / fn
        if src.is_file():
            shutil.copy2(src, out_bf16_dir / fn)
    new_cfg = json.loads(json.dumps(cfg))
    new_cfg["text_config"]["num_hidden_layers"] = len(keep_llm)
    new_cfg["text_config"]["layer_types"] = [ltypes[i] for i in keep_llm]
    (out_bf16_dir / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    save_file(new_sd, str(out_bf16_dir / "model.safetensors"))
    del new_sd

    student = AutoModelForImageTextToText.from_pretrained(
        out_bf16_dir, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    student.train()
    for p in student.parameters():
        p.requires_grad_(False)
    student.model.language_model.gradient_checkpointing_enable()

    adapter_params = []
    for name, p in student.model.language_model.layers.named_parameters():
        if any(k in name for k in ("o_proj", "out_proj", "layernorm", "dt_bias")):
            p.requires_grad_(True)
            adapter_params.append(p)
    n_tr_m = sum(p.numel() for p in adapter_params) / 1e6
    print(f"[HEAL] Healing {n_tr_m:.1f}M projection/norm parameters across {len(keep_llm)} layers...", flush=True)

    student.model.visual.to("cpu")
    student.model.language_model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    opt = torch.optim.AdamW(adapter_params, lr=8e-5, weight_decay=0.0, betas=(0.9, 0.95), foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-6)
    lm_head = student.lm_head

    rng = random.Random(99)
    t_h = time.time()
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        in_emb_c, pos_c, th_c, ids_c, a_start = cached_batches[rng.randrange(len(cached_batches))]
        in_emb = in_emb_c.to("cuda:0", dtype=torch.bfloat16)
        pos_ids = pos_c.to("cuda:0")
        th = th_c.to("cuda:0", dtype=torch.bfloat16)
        ids = ids_c.to("cuda:0")

        sout = student.model.language_model(inputs_embeds=in_emb, position_ids=pos_ids)
        sh = sout.last_hidden_state

        s0 = max(0, a_start - 2)
        with torch.no_grad():
            t_logits = lm_head(th[:, s0:-1]).float()
        s_logits = lm_head(sh[:, s0:-1]).float()
        tgt_ids = ids[:, s0 + 1 :]

        kl = F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean")
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), tgt_ids.reshape(-1))
        mse = F.mse_loss(sh[:, s0:].float(), th[:, s0:].float())
        loss = 0.6 * kl + 0.3 * ce + 0.1 * mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
        opt.step()
        sched.step()
        if st in (1, 50, 100, 150, steps):
            with torch.no_grad():
                acc = (s_logits.argmax(-1) == t_logits.argmax(-1)).float().mean().item() * 100.0
            print(
                f"[HEAL] step {st:3d}/{steps}: loss={loss.item():.4f} kl={kl.item():.4f} top1_match={acc:.1f}%",
                flush=True,
            )

    healed_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in student.state_dict().items()}
    del student, opt
    torch.cuda.empty_cache()
    save_file(healed_sd, str(out_bf16_dir / "model.safetensors"))
    del healed_sd
    print(f"[HEAL] Saved healed {len(keep_llm)}L+27V student -> {out_bf16_dir} ({time.time() - t_h:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build quantized / megakernel Qwen3.5-9B checkpoints for RTX 5090D.")
    p.add_argument("--mode", choices=["mixed", "train_mtp", "attach_mtp", "heal_pruned"], required=True)
    p.add_argument("--model", required=True, help="Source Hugging Face checkpoint directory.")
    p.add_argument("--episodes-dir", default="", help="Optional calibration episodes directory.")
    p.add_argument("--bi-json", default="", help="Optional layer Block-Influence scores JSON for pruning.")
    p.add_argument("--out-root", default="./exported_5090d_models", help="Output root directory for mixed mode.")
    p.add_argument("--no-pruned", action="store_true")
    p.add_argument("--emit-pruned", type=int, default=1)
    p.add_argument("--mtp-init", default="", help="Initial BF16 MTP safetensors path for train_mtp.")
    p.add_argument("--mtp-save", default="./mtp_trained.safetensors", help="Output MTP safetensors path.")
    p.add_argument("--rich-actions-json", default="", help="Optional rich JSON action pool for MTP distillation.")
    p.add_argument("--out-dir", default="", help="Output model directory for attach_mtp / heal_pruned.")
    p.add_argument("--n-drop-llm", type=int, default=6)
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()

    ep_dir = Path(args.episodes_dir) if args.episodes_dir else None
    if args.mode == "mixed":
        bi = Path(args.bi_json) if args.bi_json else None
        run_export_mixed_and_pruned(
            Path(args.model),
            ep_dir,
            bi,
            Path(args.out_root),
            emit_pruned=(not args.no_pruned) and bool(args.emit_pruned),
        )
    elif args.mode == "train_mtp":
        if ep_dir is None or not args.mtp_init:
            raise ValueError("--episodes-dir and --mtp-init are required for train_mtp")
        run_train_mtp(
            Path(args.model),
            Path(args.mtp_init),
            Path(args.rich_actions_json) if args.rich_actions_json else None,
            ep_dir,
            Path(args.out_dir) if args.out_dir else None,
            Path(args.mtp_save),
            steps=args.steps,
        )
    elif args.mode == "attach_mtp":
        if not args.out_dir:
            raise ValueError("--out-dir is required for attach_mtp")
        attach_mtp_to_model(Path(args.model), Path(args.mtp_save), Path(args.out_dir))
    elif args.mode == "heal_pruned":
        if ep_dir is None or not args.bi_json or not args.out_dir:
            raise ValueError("--episodes-dir, --bi-json, and --out-dir are required for heal_pruned")
        run_heal_pruned(
            Path(args.model),
            Path(args.bi_json),
            ep_dir,
            Path(args.rich_actions_json) if args.rich_actions_json else None,
            Path(args.out_dir),
            n_drop_llm=args.n_drop_llm,
            steps=args.steps,
        )


if __name__ == "__main__":
    main()
