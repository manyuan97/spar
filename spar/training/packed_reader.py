"""Unified pre-packed multimodal shard reader for Stage 1 CPT (SPAR Section 3.1).

Reads pre-packed NPY shard releases (``output.index``, ``*_tokens.data.npy``,
``*_token_types.data.npy``, ``*_metas.data``, optional ``selection.json`` + ``rows.npy``)
as well as pack-locality ``.bin`` JPEG containers (single contiguous ``os.pread`` per
packed row to avoid random disk I/O).

Outputs per-document-isolated tensors ready for ``verl`` ``no_padding`` + ``use_remove_padding``:
  - ``input_ids``: ``(L,)`` int64
  - ``position_ids``: ``(4, L)`` int64 — row 0 resets to 0 at every sub-document boundary;
    rows 1..3 hold per-document M-RoPE positions resetting at every sub-document boundary
  - ``loss_mask``: ``(L,)`` int64 — 1 on supervised target tokens (``token_type == 32``),
    0 on token 0 of every sub-document and on all prompt/visual tokens
  - ``multi_modal_inputs``: concatenated image/video pixel and grid tensors cast to ``pixel_dtype``
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import math
import os
import random
import re
import warnings
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

IGNORE_TYPE = 31
SUPERVISED_TYPE = 32


class UnreadableMediaError(RuntimeError):
    """Media I/O or video/image decode failure eligible for worker-side replacement."""


def _build_or_load_jsonl_offsets(meta_path: str, cache_dir: Path | None = None) -> np.ndarray:
    """Return int64 byte offsets for every line in a JSONL metadata file."""
    meta = Path(meta_path)
    offset_file: Path | None = None
    if cache_dir is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(str(meta.resolve()).encode("utf-8")).hexdigest()[:16]
            offset_file = cache_dir / f"{meta.name}.{digest}.offsets.npy"
        except OSError:
            offset_file = None
    else:
        offset_file = Path(f"{meta_path}.offsets.npy")

    if offset_file is not None and offset_file.exists():
        try:
            if offset_file.stat().st_mtime >= meta.stat().st_mtime:
                return np.load(offset_file, mmap_mode="r", allow_pickle=False)
        except OSError:
            pass

    offsets: list[int] = []
    pos = 0
    with meta.open("rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            offsets.append(pos)
            pos += len(line)
    arr = np.asarray(offsets, dtype=np.int64)
    if offset_file is not None:
        try:
            tmp = offset_file.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp, arr)
            tmp.replace(offset_file)
        except OSError:
            pass
    return arr


def load_row_selection(index_path: str | Path, manifest_path: str | Path, original_rows: int) -> np.ndarray:
    """Load a filtered uint64 ``rows.npy`` index referenced by a ``selection.json`` manifest."""
    manifest_p = Path(manifest_path)
    manifest = json.loads(manifest_p.read_text())
    if manifest.get("complete") is not True or int(manifest["input_rows"]) != original_rows:
        raise ValueError(f"Row selection mismatch for {index_path}: {manifest_p}")
    rows_path = manifest_p.parent / manifest["rows_file"]
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    if rows.ndim != 1 or len(rows) == 0 or int(rows[-1]) >= original_rows:
        raise ValueError(f"Invalid row selection bounds in {rows_path}")
    return rows


def split_packed_row(
    tokens: np.ndarray,
    token_types: np.ndarray,
    metadata: dict[str, Any],
    *,
    eos_token_id: int,
    pad_token_id: int,
) -> list[dict[str, Any]]:
    """Split one packed NPY row at ``-1`` document boundaries without cross-document leakage."""
    tokens = np.asarray(tokens)
    token_types = np.asarray(token_types)
    if tokens.ndim != 1 or tokens.shape != token_types.shape:
        raise ValueError("Packed tokens and token_types must be equal-length 1D arrays")
    ends = np.flatnonzero(tokens == -1)
    media_groups = metadata.get("images_info", [])
    if len(ends) == 0 or len(ends) != len(media_groups):
        raise ValueError(f"Document boundary count {len(ends)} != media group count {len(media_groups)}")
    if np.any(tokens[ends[-1] + 1 :] != pad_token_id):
        raise ValueError("Non-padding token found after last document boundary")

    docs: list[dict[str, Any]] = []
    start = 0
    for end, media in zip(ends, media_groups, strict=True):
        end_i = int(end)
        ids = tokens[start : end_i + 1].astype(np.int64, copy=True)
        ids[-1] = int(eos_token_id)
        mask = (token_types[start : end_i + 1] == SUPERVISED_TYPE).astype(np.int64)
        # Token 0 of an independent document is never predicted from a previous document's EOS.
        mask[0] = 0
        docs.append({"input_ids": ids, "loss_mask": mask, "media": media})
        start = end_i + 1
    return docs


def media_grid(meta: dict[str, Any]) -> tuple[int, int]:
    """Recover even patch grid ``(gh, gw)`` from recorded ``vit_token_num`` and image aspect ratio."""
    temporal = (len(meta["frame_indices"]) + 1) // 2 if meta.get("is_video") else 1
    total = int(meta["vit_token_num"])
    if temporal <= 0 or total <= 0 or total % temporal:
        raise ValueError(f"Invalid recorded visual patch count: {total} / {temporal}")
    area = total // temporal
    pairs = [(h, area // h) for h in range(2, area + 1, 2) if area % h == 0 and (area // h) % 2 == 0]
    if not pairs or float(meta["height"]) <= 0 or float(meta["width"]) <= 0:
        raise ValueError("Invalid recorded visual grid dimensions")
    ratio = float(meta["height"]) / float(meta["width"])
    return min(pairs, key=lambda hw: abs(math.log(hw[0] / hw[1] / ratio)))


def _clamp_indices(indices: list[int], frame_count: int) -> list[int]:
    if not indices or any(i < 0 for i in indices) or frame_count <= 0:
        raise ValueError("Invalid video frame indices or empty video")
    return [min(i, frame_count - 1) for i in indices]


def _decode_jpeg_bytes_rgb(raw: bytes) -> torch.Tensor:
    try:
        from torchvision.io import ImageReadMode, decode_jpeg

        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        return decode_jpeg(buf, mode=ImageReadMode.RGB)
    except Exception:
        with Image.open(io.BytesIO(raw)) as img:
            return torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)


def _decode_image_path_rgb(path: str) -> torch.Tensor:
    try:
        from torchvision.io import ImageReadMode, decode_jpeg, read_file

        if path.lower().endswith((".jpg", ".jpeg")):
            return decode_jpeg(read_file(path), mode=ImageReadMode.RGB)
    except Exception:
        pass
    with Image.open(path) as img:
        return torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)


def _decode_image_sequence_frames(path: Any, indices: list[int]) -> torch.Tensor:
    paths = (
        path
        if isinstance(path, list)
        else [str(p) for p in sorted(Path(path).iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    return torch.stack([_decode_image_path_rgb(paths[i]) for i in _clamp_indices(indices, len(paths))])


def _decode_video_pyav_indexed(path: str, indices: list[int]) -> torch.Tensor | None:
    import av

    with av.open(path) as container:
        stream = container.streams.video[0] if container.streams.video else None
        if stream is None:
            raise ValueError(f"Video has no video stream: {path}")
        stream.codec_context.thread_count = 1
        pts: list[int] = []
        keys: list[int] = []
        for packet in container.demux(stream):
            if not packet.size or packet.is_discard:
                continue
            if packet.pts is None:
                return None
            pts.append(packet.pts)
            if packet.is_keyframe:
                keys.append(packet.pts)
        pts.sort()
        keys.sort()
        if len(set(pts)) != len(pts) or not pts:
            return None
        wanted_pts = [pts[i] for i in _clamp_indices(indices, len(pts))]
        groups: dict[int, set[int]] = {}
        for target in sorted(set(wanted_pts)):
            groups.setdefault(bisect_right(keys, target) - 1, set()).add(target)
        frames: dict[int, torch.Tensor] = {}
        for wanted in groups.values():
            try:
                container.seek(min(wanted), stream=stream, backward=True, any_frame=False)
            except av.FFmpegError:
                return None
            last_pts = max(wanted)
            for frame in container.decode(stream):
                if frame.pts in wanted:
                    frames[frame.pts] = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                if frame.pts is not None and frame.pts >= last_pts:
                    break
        if any(p not in frames for p in wanted_pts):
            return None
    return torch.stack([frames[p] for p in wanted_pts])


def _decode_video_pyav_seq(path: str, indices: list[int]) -> torch.Tensor:
    import av

    requested = set(indices)
    frames: dict[int, torch.Tensor] = {}
    frame_count, last = 0, None
    with av.open(path) as container:
        stream = container.streams.video[0] if container.streams.video else None
        if stream is None:
            raise ValueError(f"Video has no video stream: {path}")
        stream.codec_context.thread_count = 1
        for idx, frame in enumerate(container.decode(stream)):
            frame_count, last = idx + 1, frame
            if idx in requested:
                frames[idx] = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
            if idx >= max(indices):
                break
        clamped = _clamp_indices(indices, frame_count)
        if frame_count - 1 in clamped and frame_count - 1 not in frames and last is not None:
            frames[frame_count - 1] = torch.from_numpy(last.to_ndarray(format="rgb24")).permute(2, 0, 1)
    return torch.stack([frames[i] for i in clamped])


_TORCHCODEC_OK: bool | None = None


def _decode_video_frames(path: str, indices: list[int]) -> torch.Tensor:
    global _TORCHCODEC_OK
    if _TORCHCODEC_OK is not False:
        try:
            from torchcodec.decoders import VideoDecoder

            dec = VideoDecoder(path, device="cpu", num_ffmpeg_threads=1)
            _TORCHCODEC_OK = True
            return dec.get_frames_at(indices=_clamp_indices(indices, len(dec))).data
        except (ImportError, OSError):
            _TORCHCODEC_OK = False
        except RuntimeError as exc:
            msg = str(exc)
            if "Could not load libtorchcodec" in msg:
                _TORCHCODEC_OK = False
            elif not any(
                k in msg
                for k in (
                    "Did you add a stream before you called for a scan?",
                    "Requested next frame",
                    "no more frames",
                    "Could not seek",
                    "Failed to decode",
                )
            ):
                raise
    indexed = _decode_video_pyav_indexed(path, indices)
    if indexed is not None:
        return indexed
    return _decode_video_pyav_seq(path, indices)


class PackedNpySource:
    """Indexed reader for one pre-packed NPY dataset with bounded per-worker mmap and FD LRU caches."""

    def __init__(
        self,
        index_path: str | Path,
        *,
        packed_length: int = 8192,
        row_selection: str | Path | None = None,
        offset_cache_dir: str | Path | None = None,
        max_open_parts: int = 64,
    ) -> None:
        self.index_path = str(index_path)
        self.packed_length = int(packed_length)
        self.row_selection = str(row_selection) if row_selection else None
        self.offset_cache_dir = Path(offset_cache_dir) if offset_cache_dir else None
        self.max_open_parts = max(1, int(max_open_parts))

        self.parts: list[tuple[str, int]] = []
        index_dir = Path(self.index_path).resolve().parent
        for raw_line in Path(self.index_path).read_text().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            prefix, count_str = line.rsplit(":", 1)
            prefix_s = prefix.strip()
            if not os.path.isabs(prefix_s):
                prefix_s = str((index_dir / prefix_s).resolve())
            count = int(count_str.strip())
            if count <= 0:
                raise ValueError(f"Non-positive part count in {self.index_path}: {line}")
            self.parts.append((prefix_s, count))
        if not self.parts:
            raise ValueError(f"Empty packed index: {self.index_path}")
        self.ends = np.cumsum([c for _, c in self.parts], dtype=np.int64)
        self._selected_rows = (
            load_row_selection(self.index_path, self.row_selection, int(self.ends[-1]))
            if self.row_selection
            else None
        )
        self._length = len(self._selected_rows) if self._selected_rows is not None else int(self.ends[-1])
        self._part_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._bin_fds: OrderedDict[str, int] = OrderedDict()

    def __len__(self) -> int:
        return self._length

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_part_cache"] = OrderedDict()
        state["_bin_fds"] = OrderedDict()
        state["_selected_rows"] = None
        return state

    def _get_part(self, part_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if part_idx in self._part_cache:
            self._part_cache.move_to_end(part_idx)
            return self._part_cache[part_idx]
        prefix, count = self.parts[part_idx]
        tokens = np.load(prefix + "_tokens.data.npy", mmap_mode="r", allow_pickle=False)
        types = np.load(prefix + "_token_types.data.npy", mmap_mode="r", allow_pickle=False)
        offsets = _build_or_load_jsonl_offsets(prefix + "_metas.data", self.offset_cache_dir)
        if tokens.shape != types.shape or tokens.shape != (count, self.packed_length) or len(offsets) != count:
            raise ValueError(f"Packed shard mismatch at {prefix}: shape={tokens.shape}, offsets={len(offsets)}")
        self._part_cache[part_idx] = (tokens, types, offsets)
        while len(self._part_cache) > self.max_open_parts:
            self._part_cache.popitem(last=False)
        return self._part_cache[part_idx]

    def pread_bin_span(self, bin_path: str, offset: int, length: int) -> bytes:
        """Read a contiguous JPEG byte span via cached POSIX file descriptor + ``os.pread``."""
        fd = self._bin_fds.get(bin_path)
        if fd is None:
            fd = os.open(bin_path, os.O_RDONLY)
            self._bin_fds[bin_path] = fd
            while len(self._bin_fds) > self.max_open_parts:
                _, old_fd = self._bin_fds.popitem(last=False)
                try:
                    os.close(old_fd)
                except OSError:
                    pass
        else:
            self._bin_fds.move_to_end(bin_path)
        return os.pread(fd, length, offset)

    def read_raw_row(self, logical_index: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if not 0 <= logical_index < self._length:
            raise IndexError(logical_index)
        if self.row_selection is not None:
            if self._selected_rows is None:
                self._selected_rows = load_row_selection(self.index_path, self.row_selection, int(self.ends[-1]))
            raw_idx = int(self._selected_rows[logical_index])
        else:
            raw_idx = int(logical_index)
        part_idx = int(np.searchsorted(self.ends, raw_idx, side="right"))
        row_in_part = int(raw_idx - (int(self.ends[part_idx - 1]) if part_idx > 0 else 0))
        tokens, types, offsets = self._get_part(part_idx)
        meta_path = self.parts[part_idx][0] + "_metas.data"
        with open(meta_path, "rb") as f:
            f.seek(int(offsets[row_in_part]))
            meta = json.loads(f.readline())
        shard_dir = os.path.dirname(meta_path)
        rbp = meta.get("row_bin_path")
        if isinstance(rbp, str) and rbp and not os.path.isabs(rbp):
            meta["row_bin_path"] = os.path.normpath(os.path.join(shard_dir, rbp))
        for doc_imgs in meta.get("images_info", ()):
            for im in doc_imgs:
                bp = im.get("bin_path")
                if isinstance(bp, str) and bp and not os.path.isabs(bp):
                    im["bin_path"] = os.path.normpath(os.path.join(shard_dir, bp))
        return tokens[row_in_part], types[row_in_part], meta


class PackedRowExpander:
    """Expands compressed visual triplets in packed rows into processor inputs & per-document M-RoPE positions."""

    def __init__(
        self,
        processor: Any,
        *,
        pixel_dtype: torch.dtype = torch.bfloat16,
        skip_unreadable_media: bool = True,
    ) -> None:
        self.processor = processor
        self.pixel_dtype = pixel_dtype
        self.skip_unreadable_media = bool(skip_unreadable_media)

        tok = processor.tokenizer
        self.pad_id = int(tok.convert_tokens_to_ids("<|endoftext|>"))
        self.eos_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
        self.vision_start_id = int(tok.convert_tokens_to_ids("<|vision_start|>"))
        self.vision_end_id = int(tok.convert_tokens_to_ids("<|vision_end|>"))
        self.image_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
        self.video_id = int(tok.convert_tokens_to_ids("<|video_pad|>"))
        self.patch_size = int(getattr(processor.image_processor, "patch_size", 16))

    def _safe_media_call(self, fn, path_desc: str, *args):
        try:
            return fn(*args)
        except (OSError, RuntimeError, ValueError, EOFError, Image.DecompressionBombError) as exc:
            msg = str(exc)
            if (
                not self.skip_unreadable_media
                or getattr(exc, "errno", None) in (errno.ENOMEM, errno.EMFILE, errno.ENFILE)
                or any(s in msg.lower() for s in ("out of memory", "cannot allocate memory"))
            ):
                raise
            if (
                isinstance(exc, (OSError, EOFError, Image.DecompressionBombError))
                or type(exc).__module__ == "av.error"
                or re.search(
                    r"Could not open|Failed to|Could not seek|No valid stream|contains no frames|Expected pre-allocated|Requested next frame|no more frames|Video has no video stream|cannot identify image|truncated|Invalid data",
                    msg,
                    re.IGNORECASE,
                )
            ):
                raise UnreadableMediaError(f"{path_desc}: {type(exc).__name__}: {msg}") from exc
            raise

    def _process_media_item(
        self,
        meta: dict[str, Any],
        source: PackedNpySource,
        row_bin_buf: tuple[str, int, bytes] | None,
    ) -> dict[str, torch.Tensor]:
        from torchvision.transforms.functional import InterpolationMode, resize as tv_resize

        gh, gw = media_grid(meta)
        target_h, target_w = gh * self.patch_size, gw * self.patch_size
        kwargs: dict[str, Any] = {"do_resize": False, "return_tensors": "pt"}

        if meta.get("is_video"):
            path = meta["path"]
            indices = [int(i) for i in meta["frame_indices"]]
            if isinstance(path, list) or Path(path).is_dir():
                pixels = self._safe_media_call(_decode_image_sequence_frames, str(path), path, indices)
            else:
                pixels = self._safe_media_call(_decode_video_frames, str(path), path, indices)
            if pixels.shape[-2] != target_h or pixels.shape[-1] != target_w:
                pixels = tv_resize(pixels, [target_h, target_w], interpolation=InterpolationMode.BICUBIC, antialias=True)
            fps = meta.get("fps") or meta.get("read_image_fps") or 2.0
            kwargs.update(
                videos=[pixels],
                do_sample_frames=False,
                video_metadata=[{"fps": float(fps), "frames_indices": indices, "total_num_frames": max(indices) + 1}],
            )
            text = (
                "<|video_pad|>"
                if hasattr(self.processor, "replace_video_token")
                else "<|vision_start|><|video_pad|><|vision_end|>"
            )
        else:
            if meta.get("is_gen_task") or meta.get("image_split", -1) != -1:
                raise UnreadableMediaError("Unsupported generated/tiled image entry")
            if "bin_path" in meta:
                bpath = str(meta["bin_path"])
                off, length = int(meta["offset"]), int(meta["length"])
                if row_bin_buf is not None and row_bin_buf[0] == bpath and off >= row_bin_buf[1]:
                    rel = off - row_bin_buf[1]
                    raw_bytes = row_bin_buf[2][rel : rel + length]
                else:
                    raw_bytes = self._safe_media_call(source.pread_bin_span, bpath, bpath, off, length)
                pixels = self._safe_media_call(_decode_jpeg_bytes_rgb, f"{bpath}@{off}", raw_bytes)
            else:
                path = str(meta["path"])
                pixels = self._safe_media_call(_decode_image_path_rgb, path, path)
            if pixels.shape[-2] != target_h or pixels.shape[-1] != target_w:
                pixels = tv_resize(pixels, [target_h, target_w], interpolation=InterpolationMode.BICUBIC, antialias=True)
            kwargs["images"] = [pixels]
            text = "<|vision_start|><|image_pad|><|vision_end|>"

        result = self.processor(text=[text], **kwargs)
        if int(result["input_ids"].shape[-1]) != int(meta["image_token_num"]):
            raise ValueError(
                f"Expanded visual token count {result['input_ids'].shape[-1]} != recorded {meta['image_token_num']}"
            )
        return result

    def _expand_document(
        self,
        doc: dict[str, Any],
        source: PackedNpySource,
        row_bin_buf: tuple[str, int, bytes] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        ids_np = doc["input_ids"]
        mask_np = doc["loss_mask"]
        media = doc["media"]

        starts = np.flatnonzero(ids_np == self.vision_start_id)
        if len(starts) != len(media):
            raise ValueError(f"Visual triplet count {len(starts)} != media count {len(media)}")

        chunks: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        mm_lists: dict[str, list[torch.Tensor]] = {}
        cursor = 0

        for start, meta in zip(starts, media, strict=True):
            s = int(start)
            marker = self.video_id if meta.get("is_video") else self.image_id
            if ids_np[s : s + 3].tolist() != [self.vision_start_id, marker, self.vision_end_id]:
                raise ValueError("Malformed compressed visual triplet")
            processed = self._process_media_item(meta, source, row_bin_buf)
            expanded = processed["input_ids"][0].numpy()
            chunks.extend((ids_np[cursor:s], expanded))
            masks.extend((mask_np[cursor:s], np.zeros(len(expanded), dtype=np.int64)))
            for k in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
                if k in processed:
                    mm_lists.setdefault(k, []).append(processed[k])
            cursor = s + 3

        chunks.append(ids_np[cursor:])
        masks.append(mask_np[cursor:])

        input_ids = torch.from_numpy(np.concatenate(chunks)).long()
        loss_mask = torch.from_numpy(np.concatenate(masks)).long()
        mm_inputs: dict[str, torch.Tensor] = {}
        for k, vals in mm_lists.items():
            t = torch.cat(vals, dim=0)
            if k in ("pixel_values", "pixel_values_videos"):
                t = t.to(self.pixel_dtype)
            mm_inputs[k] = t

        text_pos = torch.arange(input_ids.shape[0], dtype=torch.long).unsqueeze(0)
        if mm_inputs:
            mm_type = torch.zeros_like(input_ids)
            mm_type[input_ids == self.image_id] = 1
            mm_type[input_ids == self.video_id] = 2
            rope_kwargs: dict[str, Any] = {}
            if "image_grid_thw" in mm_inputs:
                rope_kwargs["image_grid_thw"] = mm_inputs["image_grid_thw"]
            if "video_grid_thw" in mm_inputs:
                rope_kwargs["video_grid_thw"] = mm_inputs["video_grid_thw"]
            if hasattr(self.processor, "get_rope_index_kwargs"):
                rope_kwargs.update(self.processor.get_rope_index_kwargs(mm_inputs))
            vision_pos, _ = self.processor.get_rope_index(
                input_ids=input_ids.unsqueeze(0),
                attention_mask=torch.ones_like(input_ids).unsqueeze(0),
                mm_token_type_ids=mm_type.unsqueeze(0),
                **rope_kwargs,
            )
            position_ids = torch.cat((text_pos, vision_pos[:, 0].long()), dim=0)
        else:
            position_ids = text_pos.expand(4, -1).contiguous()

        return input_ids, position_ids, loss_mask, mm_inputs

    def expand_rows(
        self,
        source: PackedNpySource,
        logical_indices: list[int],
        *,
        max_length: int,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Expand one or more packed rows from ``source`` into one concatenated multi-document item."""
        all_ids: list[torch.Tensor] = []
        all_pos: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []
        mm_acc: dict[str, list[torch.Tensor]] = {}
        cur_len = 0

        for idx in logical_indices:
            cur_idx = idx
            for attempt in range(8):
                tokens, types, meta = source.read_raw_row(cur_idx)
                docs = split_packed_row(tokens, types, meta, eos_token_id=self.eos_id, pad_token_id=self.pad_id)

                row_bin_buf: tuple[str, int, bytes] | None = None
                if "row_bin_path" in meta and "row_bin_span" in meta:
                    span_off, span_len = int(meta["row_bin_span"][0]), int(meta["row_bin_span"][1])
                    if span_len > 0:
                        bpath = str(meta["row_bin_path"])
                        try:
                            raw = source.pread_bin_span(bpath, span_off, span_len)
                            row_bin_buf = (bpath, span_off, raw)
                        except OSError:
                            row_bin_buf = None

                row_added = 0
                for doc in docs:
                    try:
                        d_ids, d_pos, d_mask, d_mm = self._expand_document(doc, source, row_bin_buf)
                    except UnreadableMediaError as exc:
                        warnings.warn(f"Skipping unreadable CPT packed document: {exc}", RuntimeWarning, stacklevel=2)
                        continue
                    if d_ids.numel() == 0 or cur_len + int(d_ids.numel()) > max_length:
                        continue
                    if not bool((d_mask[1:] > 0).any()):
                        continue
                    all_ids.append(d_ids)
                    all_pos.append(d_pos)
                    all_masks.append(d_mask)
                    for k, v in d_mm.items():
                        mm_acc.setdefault(k, []).append(v)
                    cur_len += int(d_ids.numel())
                    row_added += 1

                if row_added > 0 or attempt == 7:
                    break
                if rng is not None:
                    cur_idx = rng.randrange(len(source))
                else:
                    cur_idx = (cur_idx + 1) % len(source)

        if not all_ids:
            raise RuntimeError(f"No valid supervised packed documents expanded from {source.index_path}")

        multi_modal_inputs = {k: torch.cat(vs, dim=0) for k, vs in mm_acc.items()}
        return {
            "input_ids": torch.cat(all_ids, dim=0),
            "position_ids": torch.cat(all_pos, dim=1),
            "loss_mask": torch.cat(all_masks, dim=0),
            "multi_modal_inputs": multi_modal_inputs,
        }
