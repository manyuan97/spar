"""Distributed continual pre-training & co-SFT datasets and packing utilities (SPAR Section 3.1--3.2)."""
from __future__ import annotations

from typing import Any

from .cpt_packing import (
    PackedSequence,
    StepStratifiedSchedule,
    bucket_image_resolution,
    pack_sequences_bfd,
)

__all__ = [
    "EpisodeSFTDataset",
    "MixedPackedCPTDataset",
    "PackedNpySource",
    "PackedRowExpander",
    "PackedSequence",
    "StepStratifiedSchedule",
    "bucket_image_resolution",
    "episode_tokens",
    "pack_sequences_bfd",
]

_LAZY_EXPORTS = {
    "MixedPackedCPTDataset": ("spar.training.cpt_dataset", "MixedPackedCPTDataset"),
    "PackedNpySource": ("spar.training.packed_reader", "PackedNpySource"),
    "PackedRowExpander": ("spar.training.packed_reader", "PackedRowExpander"),
    "EpisodeSFTDataset": ("spar.training.sft_dataset", "EpisodeSFTDataset"),
    "episode_tokens": ("spar.training.sft_tokens", "episode_tokens"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
