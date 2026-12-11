"""Step-stratified pre-packed CPT dataset for ``verl.trainer.sft_trainer`` (SPAR Section 3.1).

Combines two pre-packed multimodal NPY streams:
  1. General/embodied VLM stream (e.g., 8192-token shards with optional ``selection.json`` + ``rows.npy``,
     optionally combining ``vlm_rows_per_item=2`` rows into a 16K packed item).
  2. Physical robot trajectory stream (pack-locality ``.bin`` + 16384-token pre-packed NPY shards).

Key efficiency properties:
  - Fixed target sequence length per item (~16K) eliminates DP sequence-length stragglers.
  - Homogeneous modality per DP tuple: each item carries a 1-token modality length tag, and verl's
    balanced distributed sampler (``stratify_length_tags = True``) deals contiguous same-tag tuples
    across DP ranks while maintaining the target ``eef_ratio`` (~0.35) on every optimizer step.
  - Sampling WITHOUT replacement: each stream-local counter maps to a row through a keyed, stateless
    Feistel permutation (re-keyed every full pass), guaranteeing every row is visited once per pass
    with O(1) memory and clean step resumption.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spar.training.packed_reader import PackedNpySource, PackedRowExpander

PIXEL_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _det_int(seed: int, stream_tag: int, index: int, slot: int, mod: int) -> int:
    payload = f"{seed}:{stream_tag}:{index}:{slot}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod


def _keyed_permute(x: int, n: int, key: str, rounds: int = 4) -> int:
    """Stateless bijection on ``[0, n)`` via a balanced Feistel network with cycle walking."""
    if n <= 1:
        return 0
    bits = max(2, (n - 1).bit_length())
    bits += bits & 1
    half = bits // 2
    mask = (1 << half) - 1
    key_b = key.encode()
    while True:
        left, right = x >> half, x & mask
        for rnd in range(rounds):
            digest = hashlib.blake2b(key_b + b":%d:%d" % (rnd, right), digest_size=8).digest()
            left, right = right, left ^ (int.from_bytes(digest, "little") & mask)
        x = (left << half) | right
        if x < n:
            return x


class _ModalityLengthTags:
    """O(1)-memory sequence of per-item modality length tags (robot vs VLM)."""

    def __init__(self, dataset: MixedPackedCPTDataset, *, eef_tag: int, vlm_tag: int) -> None:
        self._dataset = dataset
        self._eef_tag = int(eef_tag)
        self._vlm_tag = int(vlm_tag)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> int:
        if not 0 <= index < len(self._dataset):
            raise IndexError(index)
        return self._eef_tag if self._dataset.is_eef_index(int(index)) else self._vlm_tag

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class MixedPackedCPTDataset(Dataset):
    """``verl.trainer.sft_trainer`` custom dataset mixing pre-packed VLM and robot streams.

    Config keys (passed via ``+data.*`` or ``data.*``):
      - ``vlm_index_path``: path to VLM ``output.index`` (optional if training robot-only)
      - ``vlm_row_selection``: optional path to ``selection.json`` (with sibling ``rows.npy``)
      - ``vlm_packed_length``: packed row width of VLM shards (default 8192)
      - ``vlm_rows_per_item``: number of VLM rows concatenated per item (default 2 -> ~16K)
      - ``eef_index_path``: path to robot trajectory ``output.index`` (optional if VLM-only)
      - ``eef_row_selection``: optional path to robot ``selection.json``
      - ``eef_packed_length``: packed row width of robot shards (default 16384)
      - ``eef_rows_per_item``: number of robot rows per item (default 1 -> ~16K)
      - ``eef_ratio``: fraction of items drawn from the robot stream (default 0.35)
      - ``dp_block_size``: contiguous same-modality items per DP micro-batch (default 1)
      - ``virtual_epoch_size``: logical dataset length per epoch (default ``total_steps * batch``)
      - ``max_length``: hard token ceiling per returned item (default 16384)
      - ``pixel_dtype``: ``bf16`` (default) or ``fp32``
      - ``offset_cache_dir``: local NVMe/tmp directory for JSONL metadata byte-offset caches
      - ``skip_unreadable_media``: skip corrupt media documents and draw replacements (default True)
      - ``seed``: deterministic stream permutation seed (default 42)
    """

    def __init__(
        self,
        parquet_files: Any,
        tokenizer: Any,
        config: Any,
        processor: Any,
        max_samples: int = -1,
    ) -> None:
        if processor is None:
            raise ValueError("MixedPackedCPTDataset requires a multimodal processor")
        self.processor = processor
        self.max_length = int(config.get("max_length", 16384))
        self.pixel_dtype = PIXEL_DTYPES[str(config.get("pixel_dtype", "bf16"))]
        self.skip_unreadable_media = bool(config.get("skip_unreadable_media", True))
        self.seed = int(config.get("seed", 42))
        self.dp_block_size = max(1, int(config.get("dp_block_size", 1)))
        self.offset_cache_dir = config.get("offset_cache_dir", None)

        vlm_index = config.get("vlm_index_path", None)
        eef_index = config.get("eef_index_path", None)
        if not vlm_index and not eef_index and parquet_files:
            first = parquet_files if isinstance(parquet_files, str) else list(parquet_files)[0]
            if Path(first).exists():
                eef_index = str(first)

        self.vlm_source = (
            PackedNpySource(
                vlm_index,
                packed_length=int(config.get("vlm_packed_length", 8192)),
                row_selection=config.get("vlm_row_selection", None),
                offset_cache_dir=self.offset_cache_dir,
            )
            if vlm_index
            else None
        )
        self.eef_source = (
            PackedNpySource(
                eef_index,
                packed_length=int(config.get("eef_packed_length", 16384)),
                row_selection=config.get("eef_row_selection", None),
                offset_cache_dir=self.offset_cache_dir,
            )
            if eef_index
            else None
        )
        if self.vlm_source is None and self.eef_source is None:
            raise ValueError("MixedPackedCPTDataset requires at least one of vlm_index_path or eef_index_path")

        self.vlm_rows_per_item = max(1, int(config.get("vlm_rows_per_item", 2)))
        self.eef_rows_per_item = max(1, int(config.get("eef_rows_per_item", 1)))
        if self.vlm_source is None:
            self.eef_ratio = 1.0
        elif self.eef_source is None:
            self.eef_ratio = 0.0
        else:
            self.eef_ratio = float(config.get("eef_ratio", 0.35))

        default_len = max(
            len(self.eef_source) if self.eef_source is not None else 0,
            len(self.vlm_source) if self.vlm_source is not None else 0,
        )
        virtual_len = int(config.get("virtual_epoch_size", min(default_len, 100_000)))
        if 0 < max_samples < virtual_len:
            virtual_len = max_samples
        self._length = max(1, virtual_len)
        vlm_tag = max(1, self.max_length - 1)
        self.estimated_lengths = _ModalityLengthTags(self, eef_tag=self.max_length, vlm_tag=vlm_tag)
        self.stratify_length_tags = True

        self._expander: PackedRowExpander | None = None
        print(
            f"MixedPackedCPTDataset: len={self._length}, max_length={self.max_length}, "
            f"eef_ratio={self.eef_ratio:.2f}, dp_block_size={self.dp_block_size}, "
            f"vlm_rows={len(self.vlm_source) if self.vlm_source else 0} (x{self.vlm_rows_per_item}), "
            f"eef_rows={len(self.eef_source) if self.eef_source else 0} (x{self.eef_rows_per_item})"
        )

    def _get_expander(self) -> PackedRowExpander:
        if self._expander is None:
            self._expander = PackedRowExpander(
                self.processor,
                pixel_dtype=self.pixel_dtype,
                skip_unreadable_media=self.skip_unreadable_media,
            )
        return self._expander

    def __len__(self) -> int:
        return self._length

    def _eef_mask(self, indices: np.ndarray) -> np.ndarray:
        if self.eef_source is None or self.eef_ratio <= 0.0:
            return np.zeros(indices.shape, dtype=bool)
        if self.vlm_source is None or self.eef_ratio >= 1.0:
            return np.ones(indices.shape, dtype=bool)
        blocks = indices // self.dp_block_size
        return np.floor((blocks + 1) * self.eef_ratio) > np.floor(blocks * self.eef_ratio)

    def _eef_blocks_before(self, block_id: int) -> int:
        if self.eef_source is None or self.eef_ratio <= 0.0:
            return 0
        if self.vlm_source is None or self.eef_ratio >= 1.0:
            return block_id
        return int(block_id * self.eef_ratio)

    def stream_local_index(self, index: int) -> int:
        """Position of ``index`` among the items of its own modality stream."""
        block_id, offset = divmod(index, self.dp_block_size)
        eef_before = self._eef_blocks_before(block_id)
        if self.is_eef_index(index):
            return eef_before * self.dp_block_size + offset
        return (block_id - eef_before) * self.dp_block_size + offset

    def _rows_for(self, stream_tag: int, local: int, rows_per_item: int, n: int) -> list[int]:
        rows = []
        for slot in range(rows_per_item):
            q = local * rows_per_item + slot
            epoch_pass, pos = divmod(q, n)
            rows.append(_keyed_permute(pos, n, f"{self.seed}:{stream_tag}:{epoch_pass}"))
        return rows

    def is_eef_index(self, index: int) -> bool:
        if self.eef_source is None:
            return False
        if self.vlm_source is None:
            return True
        block_id = index // self.dp_block_size
        if self.eef_ratio <= 0.0:
            return False
        if self.eef_ratio >= 1.0:
            return True
        prev_cnt = int(block_id * self.eef_ratio)
        cur_cnt = int((block_id + 1) * self.eef_ratio)
        return cur_cnt > prev_cnt

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < self._length:
            raise IndexError(index)
        expander = self._get_expander()
        rng = random.Random(self.seed * 1_000_003 + index)
        local = self.stream_local_index(index)

        if self.is_eef_index(index):
            assert self.eef_source is not None
            row_ids = self._rows_for(1, local, self.eef_rows_per_item, len(self.eef_source))
            return expander.expand_rows(self.eef_source, row_ids, max_length=self.max_length, rng=rng)

        assert self.vlm_source is not None
        row_ids = self._rows_for(0, local, self.vlm_rows_per_item, len(self.vlm_source))
        return expander.expand_rows(self.vlm_source, row_ids, max_length=self.max_length, rng=rng)
