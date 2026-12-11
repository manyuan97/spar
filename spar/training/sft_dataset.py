"""Full-episode JSONL dataset for Stage 2 Co-SFT (``verl.trainer.sft_trainer`` ``data.custom_cls``).

Reads multi-turn embodied episodes and general VLM anchor conversations from JSONL files
with lazy O(1)-memory byte-offset indexing, exact rollout tokenization (``sft_tokens.episode_tokens``),
assistant-only cross-entropy masking, and M-RoPE 4-row position IDs up to 278K context tokens.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spar.training.sft_tokens import episode_tokens

try:
    import orjson as _json_fast
except ImportError:
    _json_fast = json

PIXEL_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _index_cache_paths(path: Path) -> tuple[Path, Path]:
    st = path.stat()
    sig = hashlib.sha1(f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]
    shared = path.parent / f".{path.name}.{sig}.idx.npz"
    local_base = Path(os.environ.get("LOCAL_DIR") or f"/var/tmp/spar_sft_idx_{os.getuid()}")
    local = local_base / f"{path.name}.{sig}.idx.npz"
    return shared, local


def _build_or_load_file_index(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(offsets int64, byte_lens int32, est_lens int32)`` for all non-empty lines of ``path``."""
    shared_cache, local_cache = _index_cache_paths(path)
    for cand in (local_cache, shared_cache):
        if cand.is_file():
            try:
                with np.load(cand) as z:
                    return z["offsets"], z["byte_lens"], z["est_lens"]
            except Exception:  # noqa: BLE001
                pass

    local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
    global_rank = int(os.environ.get("RANK", "0") or 0)
    local_cache.parent.mkdir(parents=True, exist_ok=True)

    if local_rank != 0:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600.0:
            for cand in (local_cache, shared_cache):
                if cand.is_file():
                    try:
                        with np.load(cand) as z:
                            return z["offsets"], z["byte_lens"], z["est_lens"]
                    except Exception:  # noqa: BLE001
                        pass
            time.sleep(0.2)

    offsets_l: list[int] = []
    blens_l: list[int] = []
    ests_l: list[int] = []
    pos = 0
    with path.open("rb") as fh:
        for raw_line in fh:
            stripped = raw_line.rstrip(b"\r\n")
            if stripped:
                line = stripped.decode("utf-8")
                rec = _json_fast.loads(stripped)
                turn_n = int(rec.get("turn_n", 0) or 0)
                image_n = int(rec.get("image_n", 0) or 0)
                if image_n > 0:
                    est = max(image_n * 280 + turn_n * 220 + 600, image_n * 280 + len(line) // 4)
                else:
                    est = max(len(line) // 4, 1)
                offsets_l.append(pos)
                blens_l.append(len(stripped))
                ests_l.append(est)
            pos += len(raw_line)

    offsets = np.asarray(offsets_l, dtype=np.int64)
    byte_lens = np.asarray(blens_l, dtype=np.int32)
    est_lens = np.asarray(ests_l, dtype=np.int32)

    tmp_local = local_cache.with_name(f".tmp.{os.getpid()}.{local_cache.name}")
    try:
        np.savez(tmp_local, offsets=offsets, byte_lens=byte_lens, est_lens=est_lens)
        os.replace(tmp_local, local_cache)
    except OSError:
        try:
            tmp_local.unlink(missing_ok=True)
        except OSError:
            pass

    if global_rank == 0 and not shared_cache.is_file():
        tmp_shared = shared_cache.with_name(f".tmp.{os.getpid()}.{shared_cache.name}")
        try:
            np.savez(tmp_shared, offsets=offsets, byte_lens=byte_lens, est_lens=est_lens)
            os.replace(tmp_shared, shared_cache)
        except OSError:
            try:
                tmp_shared.unlink(missing_ok=True)
            except OSError:
                pass

    return offsets, byte_lens, est_lens


class _LazyRecords:
    """Fork/thread-safe lazy view ``(line_str, root_path)`` backed by byte offsets + ``os.pread``."""

    def __init__(
        self,
        sources: list[tuple[Path, Path]],
        file_ids: np.ndarray,
        offsets: np.ndarray,
        byte_lens: np.ndarray,
    ) -> None:
        self._sources = sources
        self._file_ids = file_ids
        self._offsets = offsets
        self._byte_lens = byte_lens
        self._pid: int = -1
        self._fds: list[int] = []

    def __getstate__(self) -> dict[str, Any]:
        return {
            "_sources": self._sources,
            "_file_ids": self._file_ids,
            "_offsets": self._offsets,
            "_byte_lens": self._byte_lens,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._pid = -1
        self._fds = []

    def _ensure_fds(self) -> list[int]:
        pid = os.getpid()
        if self._pid != pid:
            self._fds = [os.open(str(p), os.O_RDONLY) for p, _ in self._sources]
            self._pid = pid
        return self._fds

    def __len__(self) -> int:
        return int(self._offsets.shape[0])

    def __getitem__(self, idx: int | slice):
        if isinstance(idx, slice):
            return _LazyRecords(
                self._sources,
                self._file_ids[idx],
                self._offsets[idx],
                self._byte_lens[idx],
            )
        n = int(self._offsets.shape[0])
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(idx)
        fid = int(self._file_ids[idx])
        fd = self._ensure_fds()[fid]
        raw = os.pread(fd, int(self._byte_lens[idx]), int(self._offsets[idx]))
        return raw.decode("utf-8"), self._sources[fid][1]


class EpisodeSFTDataset(Dataset):
    """JSONL episode dataset for ``verl.trainer.sft_trainer``.

    Config keys:
      - ``max_length``: episodes past this ceiling are skipped (never truncated mid-turn)
      - ``pixel_dtype``: ``bf16`` (default) or ``fp32``
      - ``image_root``: root directory for relative frame paths (defaults to JSONL parent dir)
      - ``apply_chat_template_kwargs``: optional dict forwarded to ``processor.apply_chat_template``
      - ``visual_aug_prob``: probability of episode-consistent third-person photometric aug (default 0.0)
      - ``visual_aug_geometric``: whether to enable affine warp aug (default False; keep False for 3D accuracy)
      - ``lengths_file``: optional ``.npy`` exact token-length array for DP load balancing
    """

    def __init__(self, parquet_files: Any, tokenizer: Any, config: Any, processor: Any, max_samples: int = -1):
        if processor is None:
            raise ValueError("EpisodeSFTDataset requires a multimodal processor")
        files = [parquet_files] if isinstance(parquet_files, str) else list(parquet_files)
        self.processor = processor
        self.require_full_episodes = bool(config.get("require_full_episodes", False))
        self.max_length = int(config.get("max_length", 1 << 20))
        self.pixel_dtype = PIXEL_DTYPES[config.get("pixel_dtype", "bf16")]
        self.template_kwargs = dict(config.get("apply_chat_template_kwargs", {}) or {})
        raw_aug = float(config.get("visual_aug_prob", 0.0) or 0.0)
        is_val_split = all(Path(f).name.startswith("val") for f in files) if files else False
        self.visual_aug_prob = 0.0 if is_val_split else raw_aug
        self.visual_aug_geometric = False if is_val_split else bool(config.get("visual_aug_geometric", False))
        self.balance_step_tokens = bool(config.get("balance_step_tokens", config.get("stratify_length_buckets", False)))
        image_root = config.get("image_root", None)

        use_lazy = os.environ.get("SPAR_SFT_LAZY_INDEX", "1") == "1"
        if use_lazy:
            sources: list[tuple[Path, Path]] = []
            fids_parts: list[np.ndarray] = []
            offs_parts: list[np.ndarray] = []
            blens_parts: list[np.ndarray] = []
            ests_parts: list[np.ndarray] = []
            for fid, file in enumerate(files):
                path = Path(file)
                root = Path(image_root) if image_root else path.parent
                sources.append((path, root))
                offs, blens, ests = _build_or_load_file_index(path)
                fids_parts.append(np.full(offs.shape[0], fid, dtype=np.int16))
                offs_parts.append(offs)
                blens_parts.append(blens)
                ests_parts.append(ests)
            if offs_parts:
                file_ids = np.concatenate(fids_parts)
                offsets = np.concatenate(offs_parts)
                byte_lens = np.concatenate(blens_parts)
                est_arr = np.concatenate(ests_parts)
            else:
                file_ids = np.zeros(0, dtype=np.int16)
                offsets = np.zeros(0, dtype=np.int64)
                byte_lens = np.zeros(0, dtype=np.int32)
                est_arr = np.zeros(0, dtype=np.int32)
            self.records: Any = _LazyRecords(sources, file_ids, offsets, byte_lens)
            self.estimated_lengths: list[int] = est_arr.tolist()
        else:
            self.records = []
            self.estimated_lengths = []
            for file in files:
                path = Path(file)
                root = Path(image_root) if image_root else path.parent
                with path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.rstrip("\r\n")
                        if not line:
                            continue
                        self.records.append((line, root))
                        rec = _json_fast.loads(line)
                        turn_n = int(rec.get("turn_n", 0) or 0)
                        image_n = int(rec.get("image_n", 0) or 0)
                        if image_n > 0:
                            est = max(image_n * 280 + turn_n * 220 + 600, image_n * 280 + len(line) // 4)
                        else:
                            est = max(len(line) // 4, 1)
                        self.estimated_lengths.append(est)

        if 0 < max_samples < len(self.records):
            self.records = self.records[:max_samples]
            self.estimated_lengths = self.estimated_lengths[:max_samples]

        lengths_file = config.get("lengths_file", None)
        if lengths_file and not is_val_split:
            exact = np.load(lengths_file)
            if len(exact) < len(self.estimated_lengths):
                raise ValueError(f"{lengths_file}: {len(exact)} lengths for {len(self.estimated_lengths)} episodes")
            self.estimated_lengths = exact[: len(self.estimated_lengths)].astype(np.int64).tolist()
            print(f"episode lengths from {lengths_file} (mean {sum(self.estimated_lengths) / len(self.estimated_lengths):.0f})")
        print(
            f"EpisodeSFTDataset: {len(self.records)} episodes from {files} "
            f"(balance_step_tokens={self.balance_step_tokens}, lazy_index={use_lazy}, "
            f"visual_aug_prob={self.visual_aug_prob}, visual_aug_geometric={self.visual_aug_geometric})"
        )

    def __len__(self) -> int:
        return len(self.records)

    def item(self, index: int) -> dict[str, Any]:
        """Return one episode's tokenized tensors unbounded by ``max_length``."""
        line, root = self.records[index]
        tokens = episode_tokens(
            self.processor,
            _json_fast.loads(line),
            root,
            visual_aug_prob=self.visual_aug_prob,
            visual_aug_geometric=self.visual_aug_geometric,
            **self.template_kwargs,
        )
        input_ids = torch.tensor(tokens["input_ids"], dtype=torch.long)
        loss_mask = torch.tensor(tokens["loss_mask"], dtype=torch.long)
        vision: dict[str, list[torch.Tensor]] = {}
        for segment in tokens["vision"]:
            for key, value in segment.items():
                if key != "mm_token_type_ids":
                    vision.setdefault(key, []).append(value)
        multi_modal_inputs = {key: torch.cat(values, dim=0) for key, values in vision.items()}
        if "pixel_values" in multi_modal_inputs:
            multi_modal_inputs["pixel_values"] = multi_modal_inputs["pixel_values"].to(self.pixel_dtype)

        kwargs = {"image_grid_thw": multi_modal_inputs.get("image_grid_thw")}
        if hasattr(self.processor, "get_rope_index_kwargs"):
            kwargs.update(self.processor.get_rope_index_kwargs(multi_modal_inputs))
        mm_token_type_ids = (input_ids == self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).long()
        vision_positions, _ = self.processor.get_rope_index(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=torch.ones_like(input_ids).unsqueeze(0),
            mm_token_type_ids=mm_token_type_ids.unsqueeze(0),
            **kwargs,
        )
        text_positions = torch.arange(input_ids.shape[0], dtype=torch.long).unsqueeze(0)
        position_ids = torch.cat((text_positions, vision_positions[:, 0].long()), dim=0)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
            "multi_modal_inputs": multi_modal_inputs,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        for offset in range(len(self.records)):
            item = self.item((index + offset) % len(self.records))
            if item["input_ids"].shape[0] <= self.max_length:
                return item
            if self.require_full_episodes:
                episode_id = _json_fast.loads(self.records[index][0]).get("id", index)
                raise ValueError(f"{episode_id}: {len(item['input_ids'])} tokens exceeds max_length={self.max_length}")
        raise ValueError(f"no episode fits max_length={self.max_length}")
