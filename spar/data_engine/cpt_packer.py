"""Stage-1 CPT VLM co-training loader and 16K BFD Pack-Locality shard builder (SPAR Section 3.1).

Combines tokenized robot trajectories (from :mod:`spar.data_engine.robodesk`) with general
multimodal pre-training data (e.g., ``lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M``) into
16,384-token Best-Fit Decreasing (BFD) packed shards featuring:
  - Aspect-preserved 32x32 ViT image bucketing (:func:`spar.training.bucket_image_resolution`)
  - Step-stratified 35% robot / 65% VLM domain scheduling (:class:`spar.training.StepStratifiedSchedule`)
  - Block-diagonal attention boundary metadata (``cu_seqlens`` & ``-1`` document sentinels)
  - Contiguous Pack-Locality JPEG binary storage (``part-XXXX_frames.bin``)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spar.training.cpt_packing import (
    StepStratifiedSchedule,
    bucket_image_resolution,
    pack_sequences_bfd,
)

DEFAULT_VLM_REPO = "lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

TOKEN_TYPE_IGNORE = 31
TOKEN_TYPE_SUPERVISED = 32


@dataclass(frozen=True)
class TokenizerSpec:
    """Wrapper unifying Hugging Face tokenizers and a lightweight offline fallback."""

    name: str
    pad_id: int
    eos_id: int
    vision_start_id: int
    image_pad_id: int
    vision_end_id: int
    hf_tokenizer: Any | None = None

    def encode(self, text: str) -> list[int]:
        if self.hf_tokenizer is not None:
            return [int(x) for x in self.hf_tokenizer.encode(text, add_special_tokens=False)]
        return _fallback_encode(
            text,
            eos_id=self.eos_id,
            vision_start_id=self.vision_start_id,
            image_pad_id=self.image_pad_id,
            vision_end_id=self.vision_end_id,
        )


_FALLBACK_SPLIT_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|vision_start\|>|<\|image_pad\|>|<\|vision_end\|>|\s+|[A-Za-z0-9_]+|.)"
)


def _fallback_encode(
    text: str,
    *,
    eos_id: int,
    vision_start_id: int,
    image_pad_id: int,
    vision_end_id: int,
) -> list[int]:
    """Deterministic regex/hash tokenizer used when no HF tokenizer is requested."""
    specials = {
        "<|im_end|>": eos_id,
        "<|vision_start|>": vision_start_id,
        "<|image_pad|>": image_pad_id,
        "<|vision_end|>": vision_end_id,
    }
    ids: list[int] = []
    for piece in _FALLBACK_SPLIT_RE.findall(text):
        if not piece:
            continue
        if piece in specials:
            ids.append(specials[piece])
        else:
            # Split long words roughly into 4-char subwords to closely track BPE token counts.
            for off in range(0, len(piece), 4):
                sub = piece[off : off + 4]
                h = int.from_bytes(hashlib.blake2b(sub.encode("utf-8"), digest_size=4).digest(), "little")
                ids.append(100 + (h % 200_000))
    return ids


def load_tokenizer(tokenizer_name_or_path: str | None = None) -> TokenizerSpec:
    """Load an HF tokenizer when provided and available, otherwise return a deterministic fallback."""
    if tokenizer_name_or_path and tokenizer_name_or_path.lower() not in ("none", "fallback", "offline"):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)
            pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
            eos_id = tok.convert_tokens_to_ids("<|im_end|>")
            vs_id = tok.convert_tokens_to_ids("<|vision_start|>")
            img_id = tok.convert_tokens_to_ids("<|image_pad|>")
            ve_id = tok.convert_tokens_to_ids("<|vision_end|>")
            if all(isinstance(x, int) and x >= 0 for x in (pad_id, eos_id, vs_id, img_id, ve_id)):
                return TokenizerSpec(
                    name=str(tokenizer_name_or_path),
                    pad_id=int(pad_id),
                    eos_id=int(eos_id),
                    vision_start_id=int(vs_id),
                    image_pad_id=int(img_id),
                    vision_end_id=int(ve_id),
                    hf_tokenizer=tok,
                )
        except Exception:
            pass

    return TokenizerSpec(
        name="fallback_bpe_approx",
        pad_id=248044,
        eos_id=248046,
        vision_start_id=248053,
        image_pad_id=248056,
        vision_end_id=248054,
        hf_tokenizer=None,
    )


def grid_tokens_for_wh(width: int, height: int) -> tuple[int, int]:
    """Return ``(vit_token_num, merged_image_token_num)`` for a 32x32-aligned resolution."""
    if width <= 0 or height <= 0 or width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Bucketed resolution ({width}x{height}) must be positive multiples of 32")
    vit_tokens = (height // 16) * (width // 16)
    merged_tokens = vit_tokens // 4 + 2  # <|vision_start|> + 2x2 merged patches + <|vision_end|>
    return vit_tokens, merged_tokens


def encode_image_bytes_to_jpeg(
    raw_bytes: bytes,
    target_w: int,
    target_h: int,
    jpeg_quality: int = 90,
) -> bytes:
    """Decode raw image bytes, resize to ``(target_w, target_h)``, and re-encode as JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB").resize((target_w, target_h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()


def extract_mp4_frames(
    mp4_path: str,
    frame_indices: Sequence[int],
    target_w: int,
    target_h: int,
    jpeg_quality: int = 90,
) -> dict[int, bytes]:
    """Decode requested frame indices from a single MP4 pass and encode pre-resized JPEGs."""
    wanted = sorted(set(int(i) for i in frame_indices))
    out: dict[int, bytes] = {}
    if not wanted or not os.path.exists(mp4_path):
        return out

    def _arr_to_jpeg(arr_rgb: np.ndarray) -> bytes:
        img = Image.fromarray(arr_rgb).resize((target_w, target_h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()

    try:
        import av

        wanted_set = set(wanted)
        max_wanted = wanted[-1]
        with av.open(mp4_path) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            last_jpg: bytes | None = None
            for idx, frame in enumerate(container.decode(stream)):
                if idx in wanted_set:
                    jpg = _arr_to_jpeg(frame.to_ndarray(format="rgb24"))
                    out[idx] = jpg
                    last_jpg = jpg
                if idx >= max_wanted and len(out) == len(wanted_set):
                    break
            if len(out) < len(wanted_set) and last_jpg is not None:
                for idx in wanted:
                    out.setdefault(idx, last_jpg)
        return out
    except Exception:
        pass

    try:
        import cv2

        cap = cv2.VideoCapture(mp4_path)
        try:
            for idx in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    out[idx] = _arr_to_jpeg(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    except Exception:
        pass

    return out


# ---------------------------------------------------------------------------
# General VLM Co-Training Loader (LLaVA-OneVision-1.5-Mid-Training-85M)
# ---------------------------------------------------------------------------


def _discover_local_vlm_parquets(root: Path) -> list[Path]:
    if root.is_file() and root.suffix == ".parquet":
        return [root]
    # Prefer English caption/grounding subsets when pointing at the full 85M directory tree
    for preferred in ("coyo/EN", "sa1b/EN", "datacomp1b", "imagenet"):
        sub = root / preferred
        if sub.is_dir():
            found = sorted(sub.rglob("*.parquet"))
            if found:
                return found
    return sorted(root.rglob("*.parquet"))


def _download_one_hf_vlm_parquet(repo_id: str, cache_dir: Path) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    # Probe common subpaths in LLaVA-OneVision-1.5-Mid-Training-85M without scanning millions of files
    for sub in ("coyo/EN/part00", "sa1b/EN/part00_0", ""):
        try:
            items = list(api.list_repo_tree(repo_id=repo_id, path_in_repo=sub, repo_type="dataset", recursive=False))
            pqs = sorted(it.path for it in items if it.path.endswith(".parquet"))
            if pqs:
                local = hf_hub_download(repo_id=repo_id, filename=pqs[0], repo_type="dataset", local_dir=str(cache_dir))
                return Path(local)
        except Exception:
            continue
    raise FileNotFoundError(f"Could not locate a parquet shard inside Hugging Face dataset {repo_id}")


def load_vlm_samples(
    vlm_source: str | Path,
    *,
    num_samples: int = 32,
    cache_dir: Path = Path("/tmp/spar_vlm_cache"),
) -> list[dict[str, Any]]:
    """Load a lightweight VLM co-training slice from a local path or Hugging Face repo ID.

    Supports ``lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M`` parquet schema
    (``id``, ``image: {bytes, path}``, ``caption``) as well as generic ``conversations`` /
    ``messages`` parquet or JSONL files.
    """
    import pyarrow.parquet as pq

    if num_samples <= 0:
        return []

    src_path = Path(str(vlm_source))
    if src_path.exists():
        if src_path.is_file() and src_path.suffix == ".jsonl":
            return _load_vlm_jsonl(src_path, num_samples)
        parquet_files = _discover_local_vlm_parquets(src_path)
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found under local VLM path: {src_path}")
        source_label = src_path.name
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        parquet_files = [_download_one_hf_vlm_parquet(str(vlm_source), cache_dir)]
        source_label = str(vlm_source)

    samples: list[dict[str, Any]] = []
    for pq_file in parquet_files:
        pf = pq.ParquetFile(pq_file)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx)
            cols = set(table.column_names)
            take_n = min(table.num_rows, num_samples - len(samples))
            rows = table.slice(0, take_n).to_pylist()
            for r_idx, row in enumerate(rows):
                sample = _row_to_vlm_sample(row, cols, source_label, len(samples), r_idx)
                if sample is not None:
                    samples.append(sample)
                if len(samples) >= num_samples:
                    return samples
    return samples


def _load_vlm_jsonl(path: Path, num_samples: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row.setdefault("domain", "vlm")
            row.setdefault("task_type", "vlm_cotrain")
            row.setdefault("source", path.stem)
            out.append(row)
            if len(out) >= num_samples:
                break
    return out


def _row_to_vlm_sample(
    row: Mapping[str, Any],
    cols: set[str],
    source_label: str,
    global_idx: int,
    row_idx: int,
) -> dict[str, Any] | None:
    sample_id = str(row.get("id") or f"{source_label}#vlm_{global_idx}_{row_idx}")

    # Extract image bytes + native (W, H)
    img_bytes: bytes | None = None
    src_wh: list[int] | None = None
    raw_img = row.get("image")
    if isinstance(raw_img, dict) and raw_img.get("bytes"):
        img_bytes = bytes(raw_img["bytes"])
    elif isinstance(raw_img, (bytes, bytearray)):
        img_bytes = bytes(raw_img)

    if img_bytes:
        try:
            with Image.open(io.BytesIO(img_bytes)) as im:
                src_wh = [int(im.width), int(im.height)]
        except Exception:
            return None

    # Extract prompt / answer text
    caption = ""
    for key in ("caption", "text", "description"):
        if key in cols and row.get(key):
            caption = str(row[key]).strip()
            if caption:
                break

    if not caption and "conversations" in cols and isinstance(row.get("conversations"), list):
        convs = row["conversations"]
        user_turns = [str(c.get("value", "")).strip() for c in convs if c.get("from") in ("human", "user")]
        asst_turns = [str(c.get("value", "")).strip() for c in convs if c.get("from") in ("gpt", "assistant")]
        if user_turns and asst_turns:
            user_prompt = user_turns[0].replace("<image>", "").strip() or "Describe this image."
            caption = asst_turns[0]
        else:
            return None
    else:
        if not caption:
            return None
        user_prompt = "Provide a detailed description of the image."

    user_blocks: list[dict[str, Any]] = []
    if img_bytes is not None:
        blk: dict[str, Any] = {"type": "image", "image_bytes": img_bytes}
        if src_wh:
            blk["src_wh"] = src_wh
        user_blocks.append(blk)
    user_blocks.append({"type": "text", "text": user_prompt})

    return {
        "id": sample_id,
        "domain": "vlm",
        "task_type": "vlm_caption_grounding",
        "source": source_label,
        "turn_n": 1,
        "messages": [
            {"role": "system", "content": "You are a helpful multimodal assistant."},
            {"role": "user", "content": user_blocks},
            {"role": "assistant", "content": caption},
        ],
    }


# ---------------------------------------------------------------------------
# Sample tokenization & 16K BFD Pack-Locality shard writer
# ---------------------------------------------------------------------------


def _render_sample_to_tokens(
    sample: Mapping[str, Any],
    tokenizer: TokenizerSpec,
    *,
    max_pixels: int = 163_840,
    patch_multiple: int = 32,
) -> dict[str, Any] | None:
    """Render one robot or VLM sample into compressed token IDs, loss mask, media specs, and expanded length."""
    msgs = sample.get("messages") or []
    if len(msgs) < 3 or msgs[0].get("role") != "system":
        return None

    comp_ids: list[int] = []
    comp_types: list[int] = []
    media_specs: list[dict[str, Any]] = []

    def append_text(text: str, supervised: bool) -> None:
        ids = tokenizer.encode(text)
        comp_ids.extend(ids)
        comp_types.extend([TOKEN_TYPE_SUPERVISED if supervised else TOKEN_TYPE_IGNORE] * len(ids))

    def render_user(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        parts: list[str] = []
        for blk in content:
            if blk.get("type") == "image":
                parts.append(IMAGE_PLACEHOLDER)
                src_wh = blk.get("src_wh") or [640, 480]
                tw, th = bucket_image_resolution(
                    int(src_wh[0]),
                    int(src_wh[1]),
                    max_pixels=max_pixels,
                    patch_multiple=patch_multiple,
                )
                spec: dict[str, Any] = {"tw": tw, "th": th}
                if "mp4" in blk:
                    spec["kind"] = "mp4"
                    spec["mp4"] = str(blk["mp4"])
                    spec["frame_index"] = int(blk["frame_index"])
                elif "image_bytes" in blk:
                    spec["kind"] = "bytes"
                    spec["image_bytes"] = blk["image_bytes"]
                else:
                    spec["kind"] = "placeholder"
                media_specs.append(spec)
            elif "text" in blk:
                parts.append(str(blk["text"]))
        return "".join(parts).strip()

    sys_text = str(msgs[0]["content"]).strip()
    u0 = render_user(msgs[1]["content"])
    append_text(f"<|im_start|>system\n{sys_text}<|im_end|>\n<|im_start|>user\n{u0}<|im_end|>\n<|im_start|>assistant\n", False)

    for m in msgs[2:]:
        role = m.get("role")
        if role == "assistant":
            body = str(m["content"]).strip()
            append_text(f"{body}<|im_end|>", True)
        elif role == "user":
            uk = render_user(m["content"])
            append_text(f"\n<|im_start|>user\n{uk}<|im_end|>\n<|im_start|>assistant\n", False)

    if not comp_ids:
        return None
    if comp_ids[-1] != tokenizer.eos_id:
        comp_ids.append(tokenizer.eos_id)
        comp_types.append(TOKEN_TYPE_SUPERVISED)

    # Mark document boundary with -1 sentinel (while keeping token_type supervised on final EOS)
    comp_ids[-1] = -1
    comp_types[0] = TOKEN_TYPE_IGNORE

    vis_extra = sum(grid_tokens_for_wh(m["tw"], m["th"])[1] - 3 for m in media_specs)
    expanded_len = len(comp_ids) + vis_extra
    return {
        "id": str(sample["id"]),
        "domain": str(sample.get("domain", "robot")),
        "task_type": str(sample.get("task_type", "unknown")),
        "source": str(sample.get("source", "unknown")),
        "comp_ids": comp_ids,
        "comp_types": comp_types,
        "media_specs": media_specs,
        "expanded_len": expanded_len,
    }


def _placeholder_jpeg(tw: int, th: int, quality: int = 85) -> bytes:
    img = Image.new("RGB", (tw, th), color=(32, 32, 32))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def pack_cpt_shards(
    samples: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    *,
    tokenizer: TokenizerSpec | None = None,
    packed_length: int = 16384,
    robot_ratio: float = 0.35,
    max_pixels: int = 163_840,
    jpeg_quality: int = 90,
) -> dict[str, Any]:
    """Tokenize, decode/pre-resize media, and run step-stratified 16K BFD packing into Pack-Locality shards."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tok = tokenizer or load_tokenizer(None)

    docs: list[dict[str, Any]] = []
    skipped_over_len = 0
    mp4_requests: dict[tuple[str, int, int], set[int]] = defaultdict(set)

    for smp in samples:
        rendered = _render_sample_to_tokens(smp, tok, max_pixels=max_pixels, patch_multiple=32)
        if rendered is None:
            continue
        if rendered["expanded_len"] > packed_length:
            skipped_over_len += 1
            continue
        for ms in rendered["media_specs"]:
            if ms["kind"] == "mp4":
                mp4_requests[(ms["mp4"], ms["tw"], ms["th"])].add(ms["frame_index"])
        docs.append(rendered)

    if not docs:
        raise RuntimeError("No valid documents available for 16K BFD packing.")

    # Single-pass MP4 frame decode for all requested robot keyframes
    mp4_jpeg_cache: dict[tuple[str, int, int, int], bytes] = {}
    decoded_mp4_files = 0
    for (mp4_p, tw, th), fidxs in mp4_requests.items():
        frames = extract_mp4_frames(mp4_p, sorted(fidxs), tw, th, jpeg_quality=jpeg_quality)
        if frames:
            decoded_mp4_files += 1
            for fidx, jb in frames.items():
                mp4_jpeg_cache[(mp4_p, fidx, tw, th)] = jb

    # Step-stratified BFD packing: pack robot docs and VLM docs in separate homogeneous 16K windows
    robot_docs = [d for d in docs if d["domain"] == "robot"]
    vlm_docs = [d for d in docs if d["domain"] != "robot"]

    robot_bins_raw = pack_sequences_bfd([d["expanded_len"] for d in robot_docs], max_seq_len=packed_length) if robot_docs else []
    vlm_bins_raw = pack_sequences_bfd([d["expanded_len"] for d in vlm_docs], max_seq_len=packed_length) if vlm_docs else []

    robot_queue = [("robot", [robot_docs[i] for i in b.sample_ids], b.total_tokens) for b in robot_bins_raw]
    vlm_queue = [("vlm", [vlm_docs[i] for i in b.sample_ids], b.total_tokens) for b in vlm_bins_raw]

    # Interleave packed rows following Bresenham step-stratified schedule (default 35% robot / 65% VLM)
    schedule = StepStratifiedSchedule(robot_ratio=robot_ratio)
    scheduled_rows: list[tuple[int, str, list[dict[str, Any]], int]] = []
    r_ptr, v_ptr, step_idx = 0, 0, 0
    while r_ptr < len(robot_queue) or v_ptr < len(vlm_queue):
        desired = schedule.domain_for_step(step_idx)
        if desired == "robot" and r_ptr < len(robot_queue):
            dom, row_docs, exp_tot = robot_queue[r_ptr]
            r_ptr += 1
        elif desired == "vlm" and v_ptr < len(vlm_queue):
            dom, row_docs, exp_tot = vlm_queue[v_ptr]
            v_ptr += 1
        elif r_ptr < len(robot_queue):
            dom, row_docs, exp_tot = robot_queue[r_ptr]
            r_ptr += 1
        else:
            dom, row_docs, exp_tot = vlm_queue[v_ptr]
            v_ptr += 1
        scheduled_rows.append((step_idx, dom, row_docs, exp_tot))
        step_idx += 1

    # Write Pack-Locality shard (part-0000)
    n_rows = len(scheduled_rows)
    prefix = out_path / "part-0000"
    bin_path = out_path / "part-0000_frames.bin"
    tokens_arr = np.full((n_rows, packed_length), tok.pad_id, dtype=np.int32)
    types_arr = np.full((n_rows, packed_length), TOKEN_TYPE_IGNORE, dtype=np.uint8)

    total_bin_bytes = 0
    total_images = 0
    real_decoded_images = 0
    task_counts: Counter[str] = Counter()
    domain_doc_counts: Counter[str] = Counter()
    domain_token_counts: Counter[str] = Counter()
    total_supervised = 0
    total_expanded = 0

    with bin_path.open("wb") as bin_f, (out_path / "part-0000_metas.data").open("w") as meta_f:
        bin_cursor = 0
        for r_idx, (sched_step, dom, row_docs, row_expanded_tokens) in enumerate(scheduled_rows):
            tok_cursor = 0
            row_bin_start = bin_cursor
            images_info: list[list[dict[str, Any]]] = []
            cu_seqlens = [0]
            doc_ids: list[str] = []
            doc_tasks: list[str] = []
            doc_sources: list[str] = []

            for doc in row_docs:
                cids = doc["comp_ids"]
                ctyp = doc["comp_types"]
                clen = min(len(cids), packed_length - tok_cursor)
                tokens_arr[r_idx, tok_cursor : tok_cursor + clen] = cids[:clen]
                types_arr[r_idx, tok_cursor : tok_cursor + clen] = ctyp[:clen]
                tok_cursor += clen

                doc_media: list[dict[str, Any]] = []
                for ms in doc["media_specs"]:
                    tw, th = ms["tw"], ms["th"]
                    jb: bytes | None = None
                    if ms["kind"] == "mp4":
                        jb = mp4_jpeg_cache.get((ms["mp4"], ms["frame_index"], tw, th))
                    elif ms["kind"] == "bytes":
                        jb = encode_image_bytes_to_jpeg(ms["image_bytes"], tw, th, jpeg_quality=jpeg_quality)

                    if jb is not None:
                        real_decoded_images += 1
                    else:
                        jb = _placeholder_jpeg(tw, th, quality=jpeg_quality)

                    jlen = len(jb)
                    bin_f.write(jb)
                    v_tok, i_tok = grid_tokens_for_wh(tw, th)
                    doc_media.append(
                        {
                            "offset": bin_cursor,
                            "length": jlen,
                            "width": tw,
                            "height": th,
                            "vit_token_num": v_tok,
                            "image_token_num": i_tok,
                        }
                    )
                    bin_cursor += jlen
                    total_images += 1

                images_info.append(doc_media)
                cu_seqlens.append(cu_seqlens[-1] + doc["expanded_len"])
                doc_ids.append(doc["id"])
                doc_tasks.append(doc["task_type"])
                doc_sources.append(doc["source"])
                task_counts[doc["task_type"]] += 1
                domain_doc_counts[doc["domain"]] += 1
                domain_token_counts[doc["domain"]] += doc["expanded_len"]
                total_supervised += sum(1 for t in ctyp[:clen] if t == TOKEN_TYPE_SUPERVISED)

            total_expanded += row_expanded_tokens
            row_meta = {
                "schedule_step": sched_step,
                "domain": dom,
                "packed_length": packed_length,
                "expanded_tokens": row_expanded_tokens,
                "fill_ratio": round(row_expanded_tokens / float(packed_length), 4),
                "cu_seqlens": cu_seqlens,
                "doc_ids": doc_ids,
                "doc_tasks": doc_tasks,
                "doc_sources": doc_sources,
                "row_bin_span": [row_bin_start, bin_cursor - row_bin_start],
                "images_info": images_info,
            }
            meta_f.write(json.dumps(row_meta, separators=(",", ":")) + "\n")
        total_bin_bytes = bin_cursor

    np.save(str(prefix) + "_tokens.data.npy", tokens_arr)
    np.save(str(prefix) + "_token_types.data.npy", types_arr)
    (out_path / "output.index").write_text(f"part-0000: {n_rows}\n")

    overall_fill = total_expanded / float(n_rows * packed_length)
    # Also compute fill ratio excluding last tail bin per domain (shows steady-state BFD efficiency)
    steady_rows = [r for r in scheduled_rows if r[3] >= packed_length * 0.5]
    steady_fill = (
        sum(r[3] for r in steady_rows) / float(len(steady_rows) * packed_length)
        if steady_rows
        else overall_fill
    )

    stats = {
        "tokenizer": tok.name,
        "packed_length": packed_length,
        "target_robot_ratio": robot_ratio,
        "target_vlm_ratio": round(1.0 - robot_ratio, 4),
        "num_rows": n_rows,
        "robot_rows": len(robot_queue),
        "vlm_rows": len(vlm_queue),
        "num_docs": len(docs),
        "skipped_over_packed_length": skipped_over_len,
        "domain_doc_counts": dict(domain_doc_counts),
        "domain_token_counts": dict(domain_token_counts),
        "task_counts": dict(task_counts),
        "expanded_tokens": total_expanded,
        "supervised_tokens": total_supervised,
        "supervised_ratio": round(total_supervised / max(1, total_expanded), 4),
        "fill_ratio": round(overall_fill, 4),
        "steady_state_fill_ratio": round(steady_fill, 4),
        "total_images": total_images,
        "real_decoded_images": real_decoded_images,
        "decoded_mp4_files": decoded_mp4_files,
        "total_bin_mb": round(total_bin_bytes / 1e6, 3),
        "avg_jpeg_kb": round(total_bin_bytes / max(1, total_images) / 1024.0, 2),
    }
    (out_path / "pack_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
