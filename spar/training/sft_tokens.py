"""Multi-turn episode tokenization for Stage 2 Co-SFT (SPAR Section 3.2).

Renders exported episodes into exact rollout-aligned token sequences:
  - First turn via the model's ``apply_chat_template`` with generation prompt.
  - Each assistant response (compact kinematic reasoning or zero-CoT mode, JSON block, turn end),
    with cross-entropy ``loss_mask=1`` on valid turns and ``loss_mask=0`` on contact-jammed turns
    listed in ``record["meta"]["masked_turns"]`` (preserving full trajectory history).
  - Subsequent user observation turns rendered in O(T) after verifying byte-for-byte parity with
    ``apply_chat_template``.
  - Optional episode-consistent third-person photometric augmentation (``visual_aug_geometric=False``
    by default to preserve 3D projection geometry and wrist camera precision).
"""

from __future__ import annotations

import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

THINK_END = "\n</think>\n\n"
TURN_END = "<|im_end|>"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
_IMAGE_LOADER_THREADS = 8


def _camera_key(path: Path) -> str:
    stem = path.stem.lower()
    return stem.split("_", 1)[1] if "_" in stem else stem


def _is_third_person_robot_frame(path: Path) -> bool:
    name = path.name.lower()
    return "wrist" not in name and "eye_in_hand" not in name


def _make_episode_visual_aug(
    record: dict[str, Any], visual_aug_prob: float, visual_aug_geometric: bool = False
) -> dict[str, Any] | None:
    """Sample episode-consistent third-person camera photometric augmentation for robot episodes only.

    Never augments VLM samples (preserves grounding/bbox/OCR coordinates) and never augments wrist
    cameras (preserves millimeter-precision grasping). Defaults to photometric-only
    (``visual_aug_geometric=False``) so 3D camera projection geometry remains unperturbed.
    """
    if visual_aug_prob <= 0.0:
        return None
    src = str(record.get("source", "") or "")
    if src.startswith("vlm:") or int(record.get("turn_n", 0) or 0) < 2:
        return None
    if random.random() >= visual_aug_prob:
        return None
    return {
        "seed": random.randrange(1 << 30),
        "cam_params": {},
        "rng": random.Random(random.randrange(1 << 30)),
        "geometric": bool(visual_aug_geometric),
    }


def _sample_cam_aug_params(
    rng: random.Random, geometric: bool
) -> tuple[float, float, float, float, float, float, float, int]:
    if geometric:
        angle_rad = math.radians(rng.uniform(-3.5, 3.5))
        scale = rng.uniform(0.94, 1.06)
        tx = rng.uniform(-0.04, 0.04)
        ty = rng.uniform(-0.04, 0.04)
    else:
        angle_rad, scale, tx, ty = 0.0, 1.0, 0.0, 0.0
    brightness = rng.uniform(0.90, 1.10)
    contrast = rng.uniform(0.90, 1.10)
    noise_std = rng.uniform(2.0, 7.0) if rng.random() < 0.65 else 0.0
    jpeg_q = rng.randint(68, 92) if rng.random() < 0.50 else 0
    return (angle_rad, scale, tx, ty, brightness, contrast, noise_std, jpeg_q)


def _apply_third_person_aug(img: Any, path: Path, aug_state: dict[str, Any], frame_idx: int) -> Any:
    if not _is_third_person_robot_frame(path):
        return img
    if not isinstance(img, torch.Tensor):
        import numpy as np

        arr = np.array(img, copy=True)
        t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    else:
        t = img

    cam = _camera_key(path)
    params = aug_state["cam_params"].get(cam)
    if params is None:
        params = _sample_cam_aug_params(aug_state["rng"], bool(aug_state.get("geometric", False)))
        aug_state["cam_params"][cam] = params

    angle_rad, scale, tx, ty, brightness, contrast, noise_std, jpeg_q = params
    _, h, w = t.shape
    if aug_state.get("geometric", False) and (angle_rad != 0.0 or scale != 1.0 or tx != 0.0 or ty != 0.0):
        x = t.float().unsqueeze(0)
        ca = math.cos(angle_rad) / scale
        sa = math.sin(angle_rad) / scale
        theta = torch.tensor(
            [[[ca, -sa * (h / max(w, 1)), 2.0 * tx], [sa * (w / max(h, 1)), ca, 2.0 * ty]]],
            dtype=torch.float32,
        )
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)
    else:
        x = t.float()

    mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - mean) * contrast + mean * brightness

    if noise_std > 0.0:
        g = torch.Generator()
        g.manual_seed((aug_state["seed"] + frame_idx * 2654435761) & 0x7FFFFFFF)
        x = x + torch.randn(x.shape, generator=g, dtype=torch.float32) * noise_std

    out_u8 = x.clamp_(0.0, 255.0).to(torch.uint8)

    if jpeg_q > 0:
        try:
            from torchvision.io import ImageReadMode, decode_jpeg, encode_jpeg

            out_u8 = decode_jpeg(encode_jpeg(out_u8, quality=jpeg_q), mode=ImageReadMode.RGB)
        except Exception:
            pass
    return out_u8


def _template_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {**message, "content": [{"type": "image"} if b["type"] == "image" else b for b in message["content"]]}
        if isinstance(message["content"], list)
        else message
        for message in record["messages"]
    ]


def _frame_paths(message: dict[str, Any], root: Path) -> list[Path]:
    if not isinstance(message["content"], list):
        return []
    return [root / block["image"] for block in message["content"] if block["type"] == "image"]


def _load_image_rgb(path: Path) -> Any:
    try:
        from torchvision.io import ImageReadMode, decode_jpeg, read_file

        if path.suffix.lower() in {".jpg", ".jpeg"}:
            return decode_jpeg(read_file(str(path)), mode=ImageReadMode.RGB)
    except Exception:
        pass
    from PIL import Image

    with Image.open(path) as img:
        return img.convert("RGB")


def _can_use_fast_template(processor: Any, messages: list[dict[str, Any]], template_kwargs: dict[str, Any]) -> bool:
    if len(messages) < 4:
        return True
    if not hasattr(processor, "image_processor") or not hasattr(processor, "image_token"):
        return False
    if not hasattr(processor.image_processor, "merge_size"):
        return False
    return True


def _render_user_turn_fast(
    message: dict[str, Any], image_count_start: int, add_vision_id: bool, gen_prompt: str
) -> tuple[str, int]:
    content = message["content"]
    image_count = image_count_start
    if isinstance(content, str):
        rendered = content.strip()
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if item.get("type") == "image":
                image_count += 1
                if add_vision_id:
                    parts.append(f"Picture {image_count}: ")
                parts.append(IMAGE_PLACEHOLDER)
            elif "text" in item:
                parts.append(item["text"])
            else:
                raise ValueError(f"unexpected content item in fast renderer: {item}")
        rendered = "".join(parts).strip()
    else:
        rendered = ""
    return f"\n<|im_start|>user\n{rendered}{TURN_END}\n{gen_prompt}", image_count


def _masked_turn_indices(record: dict[str, Any]) -> set[int]:
    """Return 0-based assistant turn indices to mask from loss.

    Supports both the canonical ``record["meta"]["masked_turns"]`` list and per-message
    ``"loss_mask": 0 / False`` flags emitted by data-engine exporters.
    """
    masked: set[int] = set()
    meta = record.get("meta")
    if isinstance(meta, dict):
        raw = meta.get("masked_turns")
        if raw:
            masked.update(int(idx) for idx in raw)
    messages = record.get("messages")
    if isinstance(messages, list):
        asst_idx = 0
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                if "loss_mask" in msg and not bool(msg["loss_mask"]):
                    masked.add(asst_idx)
                asst_idx += 1
    return masked


def _resolve_template_kwargs(record: dict[str, Any], template_kwargs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Resolve effective chat-template kwargs with per-record ``enable_thinking`` override for hybrid Co-SFT."""
    rec_et = record.get("enable_thinking", None)
    if rec_et is not None:
        eff_kwargs = {**template_kwargs, "enable_thinking": bool(rec_et)}
    else:
        eff_kwargs = template_kwargs
    enable_thinking = eff_kwargs.get("enable_thinking", True) is not False
    return eff_kwargs, enable_thinking


def _format_assistant_segment(answer: dict[str, Any], enable_thinking: bool) -> str:
    content = answer["content"].strip()
    inline_think = ""
    if content.startswith("<think>") and "</think>" in content:
        end_idx = content.index("</think>")
        inline_think = content[len("<think>") : end_idx].strip()
        content = content[end_idx + len("</think>") :].strip()
    if not enable_thinking:
        return content + TURN_END
    reasoning = (answer.get("reasoning_content") or inline_think or "").strip()
    return reasoning + THINK_END + content + TURN_END


def _episode_tokens_slow(
    processor: Any,
    record: dict[str, Any],
    root: Path,
    visual_aug_prob: float = 0.0,
    visual_aug_geometric: bool = False,
    **template_kwargs: Any,
) -> dict[str, Any]:
    """Reference O(T^2) renderer calling ``apply_chat_template`` on every prefix."""
    template_kwargs, enable_thinking = _resolve_template_kwargs(record, template_kwargs)
    aug_state = _make_episode_visual_aug(record, visual_aug_prob, visual_aug_geometric=visual_aug_geometric)
    messages = _template_messages(record)
    raw = record["messages"]
    masked_turns = _masked_turn_indices(record)
    segments: list[tuple[str, list[Path], int]] = []

    first = processor.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True, **template_kwargs)
    segments.append((first, _frame_paths(raw[1], root), 0))
    for index in range(2, len(messages), 2):
        turn_idx = (index - 2) // 2
        answer = raw[index]
        trained = 0 if turn_idx in masked_turns else 1
        segments.append((_format_assistant_segment(answer, enable_thinking), [], trained))
        if index + 1 < len(messages):
            before = processor.apply_chat_template(messages[: index + 1], tokenize=False, **template_kwargs)
            after = processor.apply_chat_template(
                messages[: index + 2], tokenize=False, add_generation_prompt=True, **template_kwargs
            )
            cut = before.rindex(TURN_END) + len(TURN_END)
            if after[:cut] == before[:cut]:
                suffix = after[cut:]
            else:
                user_start = after.rindex("\n<|im_start|>user\n")
                if not after[:user_start].endswith(TURN_END):
                    raise ValueError(f"{record['id']}: the template renders turn {index} differently once it goes on")
                suffix = after[user_start:]
            segments.append((suffix, _frame_paths(raw[index + 1], root), 0))

    input_ids: list[int] = []
    loss_mask: list[int] = []
    vision: list[dict[str, Any]] = []
    frame_idx = 0
    for text, paths, trained in segments:
        if paths:
            frames = []
            for p in paths:
                im = _load_image_rgb(p)
                if aug_state is not None:
                    im = _apply_third_person_aug(im, p, aug_state, frame_idx)
                frame_idx += 1
                frames.append(im)
            batch = processor(text=[text], images=frames, return_tensors="pt")
            ids = batch.pop("input_ids")[0].tolist()
            batch.pop("attention_mask", None)
            vision.append(dict(batch))
        else:
            ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids += ids
        loss_mask += [trained] * len(ids)

    return {"input_ids": input_ids, "loss_mask": loss_mask, "vision": vision, "text": "".join(s[0] for s in segments)}


def episode_tokens(
    processor: Any,
    record: dict[str, Any],
    root: Path,
    visual_aug_prob: float = 0.0,
    visual_aug_geometric: bool = False,
    **template_kwargs: Any,
) -> dict[str, Any]:
    """Tokenize an exported episode into rollout-exact ``input_ids``, ``loss_mask``, and ``vision`` dicts."""
    template_kwargs, enable_thinking = _resolve_template_kwargs(record, template_kwargs)
    messages = _template_messages(record)
    raw = record["messages"]
    if not _can_use_fast_template(processor, messages, template_kwargs):
        return _episode_tokens_slow(
            processor,
            record,
            root,
            visual_aug_prob=visual_aug_prob,
            visual_aug_geometric=visual_aug_geometric,
            **template_kwargs,
        )

    first = processor.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True, **template_kwargs)
    add_vision_id = bool(template_kwargs.get("add_vision_id", False))
    gen_prompt = "<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")

    first_paths = _frame_paths(raw[1], root)
    if len(messages) >= 4:
        after = processor.apply_chat_template(
            messages[:4], tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        after_turn_end = after.find(TURN_END, len(first) - len(gen_prompt))
        expected_turn2 = after[after_turn_end + len(TURN_END) :] if after_turn_end != -1 else ""
        fast_turn2, _ = _render_user_turn_fast(raw[3], len(first_paths), add_vision_id, gen_prompt)
        if fast_turn2 != expected_turn2:
            return _episode_tokens_slow(
                processor,
                record,
                root,
                visual_aug_prob=visual_aug_prob,
                visual_aug_geometric=visual_aug_geometric,
                **template_kwargs,
            )

    all_paths: list[Path] = []
    segments_meta: list[tuple[str, int, int]] = []
    segments_meta.append((first, len(first_paths), 0))
    all_paths.extend(first_paths)
    img_count = len(first_paths)

    masked_turns = _masked_turn_indices(record)
    for index in range(2, len(messages), 2):
        turn_idx = (index - 2) // 2
        answer = raw[index]
        trained = 0 if turn_idx in masked_turns else 1
        segments_meta.append((_format_assistant_segment(answer, enable_thinking), 0, trained))
        if index + 1 < len(messages):
            u_paths = _frame_paths(raw[index + 1], root)
            u_text, img_count = _render_user_turn_fast(raw[index + 1], img_count, add_vision_id, gen_prompt)
            segments_meta.append((u_text, len(u_paths), 0))
            all_paths.extend(u_paths)

    if all_paths:
        aug_state = _make_episode_visual_aug(record, visual_aug_prob, visual_aug_geometric=visual_aug_geometric)
        if aug_state is not None:
            for p in all_paths:
                if _is_third_person_robot_frame(p):
                    cam = _camera_key(p)
                    if cam not in aug_state["cam_params"]:
                        aug_state["cam_params"][cam] = _sample_cam_aug_params(
                            aug_state["rng"], bool(aug_state.get("geometric", False))
                        )

        def _load_one(idx_path: tuple[int, Path]) -> Any:
            idx, p = idx_path
            im = _load_image_rgb(p)
            if aug_state is not None:
                im = _apply_third_person_aug(im, p, aug_state, idx)
            return im

        if len(all_paths) >= 4:
            with ThreadPoolExecutor(max_workers=min(_IMAGE_LOADER_THREADS, len(all_paths))) as pool:
                all_images = list(pool.map(_load_one, enumerate(all_paths)))
        else:
            all_images = [_load_one((i, p)) for i, p in enumerate(all_paths)]
        vision_all = processor.image_processor(images=all_images, return_tensors="pt")
        grid_thw = vision_all["image_grid_thw"]
        merge_len = processor.image_processor.merge_size ** 2
    else:
        vision_all = None
        grid_thw = None
        merge_len = 1

    img_token = processor.image_token
    seg_texts: list[str] = []
    seg_trained: list[int] = []
    img_cursor = 0
    for text, count, trained in segments_meta:
        if count > 0:
            parts = text.split(img_token)
            if len(parts) != count + 1:
                return _episode_tokens_slow(
                    processor,
                    record,
                    root,
                    visual_aug_prob=visual_aug_prob,
                    visual_aug_geometric=visual_aug_geometric,
                    **template_kwargs,
                )
            out_parts = [parts[0]]
            for k in range(count):
                n_tok = int(grid_thw[img_cursor + k].prod().item()) // merge_len
                out_parts.append(img_token * n_tok)
                out_parts.append(parts[k + 1])
            text = "".join(out_parts)
            img_cursor += count
        seg_texts.append(text)
        seg_trained.append(trained)

    encoded = processor.tokenizer(seg_texts, add_special_tokens=False)["input_ids"]
    input_ids: list[int] = []
    loss_mask: list[int] = []
    for ids, trained in zip(encoded, seg_trained, strict=True):
        input_ids.extend(ids)
        loss_mask.extend([trained] * len(ids))

    vision = [dict(vision_all)] if vision_all is not None else []
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "vision": vision,
        "text": "".join(s[0] for s in segments_meta),
    }
