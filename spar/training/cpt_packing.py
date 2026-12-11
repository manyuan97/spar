"""Step-stratified 16K BFD packing & aspect-preserved 32x32 ViT bucketing (SPAR Section 3.1).

Prevents catastrophic forgetting of general VLM capabilities during 44B-token continual
pre-training while maximizing GPU utilization (~98% packing density):
  - **Best-Fit Decreasing (BFD) packing**: packs variable-length multi-turn robot episodes
    or VLM samples into 16,384-token windows with block-diagonal attention masks.
  - **Aspect-preserved 32x32 ViT bucketing**: snaps camera resolutions to multiples of 32
    within a pixel budget so spatial aspect ratios are preserved for 3D manipulation.
  - **Step-stratified scheduling**: alternates dedicated robot steps (~35%) and general VLM
    steps (~65%) to avoid heterogeneous-length stragglers across distributed data-parallel ranks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PackedSequence:
    """Single packed training window containing disjoint sample IDs."""

    sample_ids: tuple[int, ...]
    total_tokens: int
    capacity: int

    @property
    def fill_ratio(self) -> float:
        return self.total_tokens / float(self.capacity)


def pack_sequences_bfd(
    sample_lengths: Sequence[int],
    max_seq_len: int = 16384,
) -> list[PackedSequence]:
    """Pack variable-length samples into fixed ``max_seq_len`` bins using Best-Fit Decreasing.

    Samples longer than ``max_seq_len`` are placed in dedicated singleton windows (truncated
    downstream by the collator) so no sample is silently dropped.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    indexed = sorted(enumerate(sample_lengths), key=lambda kv: kv[1], reverse=True)

    bins_ids: list[list[int]] = []
    bins_rem: list[int] = []

    for idx, length in indexed:
        eff_len = min(int(length), max_seq_len)
        best_bin = -1
        best_rem_after = max_seq_len + 1
        for b_idx, rem in enumerate(bins_rem):
            if rem >= eff_len and (rem - eff_len) < best_rem_after:
                best_bin = b_idx
                best_rem_after = rem - eff_len
        if best_bin >= 0:
            bins_ids[best_bin].append(idx)
            bins_rem[best_bin] -= eff_len
        else:
            bins_ids.append([idx])
            bins_rem.append(max_seq_len - eff_len)

    return [
        PackedSequence(
            sample_ids=tuple(ids),
            total_tokens=max_seq_len - rem,
            capacity=max_seq_len,
        )
        for ids, rem in zip(bins_ids, bins_rem)
    ]


def bucket_image_resolution(
    width: int,
    height: int,
    max_pixels: int = 262_144,
    patch_multiple: int = 32,
) -> tuple[int, int]:
    """Snap ``(width, height)`` to multiples of ``patch_multiple`` preserving aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")
    scale = min(1.0, math.sqrt(max_pixels / float(width * height)))
    new_w = max(patch_multiple, int(round((width * scale) / patch_multiple)) * patch_multiple)
    new_h = max(patch_multiple, int(round((height * scale) / patch_multiple)) * patch_multiple)
    while new_w * new_h > max_pixels and max(new_w, new_h) > patch_multiple:
        if new_w >= new_h:
            new_w -= patch_multiple
        else:
            new_h -= patch_multiple
    return new_w, new_h


@dataclass(frozen=True)
class StepStratifiedSchedule:
    """Deterministic step-stratified schedule alternating robot and general VLM updates.

    Default ``robot_ratio=0.35`` matches SPAR Stage-1 CPT (~35% physical robot trajectories,
    ~65% general VLM grounding/reasoning/GUI corpora) with zero cross-modality rank skew.
    """

    robot_ratio: float = 0.35

    def domain_for_step(self, global_step: int) -> str:
        """Return ``'robot'`` or ``'vlm'`` using Bresenham error-diffusion stratification."""
        if not (0.0 <= self.robot_ratio <= 1.0):
            raise ValueError("robot_ratio must lie in [0, 1]")
        if global_step < 0:
            raise ValueError("global_step must be non-negative")
        prev_count = math.floor(global_step * self.robot_ratio + 1e-12)
        curr_count = math.floor((global_step + 1) * self.robot_ratio + 1e-12)
        return "robot" if curr_count > prev_count else "vlm"
