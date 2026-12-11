"""Anchored Periodic Vision Compaction & hybrid prefix-cache history management (SPAR Section 4.1).

Retains the Turn-0 global goal anchor frames plus the latest ``W`` recent camera turns while
evicting older intermediate camera images (preserving their lightweight JSON state-action
history) once every ``M`` turns so ``(M - 1) / M`` steps achieve 100% prefix cache hits and
long-horizon 40--180+ step episodes remain bounded within edge GPU memory budgets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spar.inference.suffix_spec import (
    AnchoredCompactionConfig,
    select_retained_visual_turns,
    should_compact_history,
)


@dataclass
class VisualTurnRecord:
    """One recorded robot control turn for incremental prefix reconstruction."""

    user_full_text: str
    user_compact_text: str
    images: list[Any]
    image_uuids: list[str]
    assistant_text: str
    assistant_reasoning: str = ""


@dataclass
class AnchoredVisualHistory:
    """Manages incremental multi-turn visual history with Anchored Periodic Vision Compaction."""

    system_prompt: str
    compaction: AnchoredCompactionConfig = field(default_factory=AnchoredCompactionConfig)
    enabled: bool = False
    turns: list[VisualTurnRecord] = field(default_factory=list)
    last_compacted_turn: int = 0
    _prompt_prefix: str = field(init=False, default="")
    _active_images: list[Any] = field(init=False, default_factory=list)
    _active_uuids: list[str] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self._prompt_prefix = f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
        self._active_images = []
        self._active_uuids = []

    @property
    def turn_idx(self) -> int:
        return len(self.turns)

    @property
    def prompt_prefix(self) -> str:
        return self._prompt_prefix

    @property
    def active_images(self) -> list[Any]:
        return self._active_images

    @property
    def active_uuids(self) -> list[str]:
        return self._active_uuids

    def maybe_compact(self) -> bool:
        """Compact historical visual turns at periodic boundaries ``M`` past window ``W``.

        Returns ``True`` if compaction ran on this turn.
        """
        if not self.enabled:
            return False
        t = self.turn_idx
        if t <= self.compaction.recent_window_w:
            return False
        if (t - self.last_compacted_turn) < self.compaction.period_m and not should_compact_history(
            t, self.compaction
        ):
            return False
        if t == self.last_compacted_turn:
            return False

        keep_turns = set(select_retained_visual_turns(t, self.compaction))
        parts = [f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"]
        new_imgs: list[Any] = []
        new_uuids: list[str] = []
        for idx, rec in enumerate(self.turns):
            if idx in keep_turns:
                parts.append(f"<|im_start|>user\n{rec.user_full_text}<|im_end|>\n")
                new_imgs.extend(rec.images)
                new_uuids.extend(rec.image_uuids)
            else:
                parts.append(f"<|im_start|>user\n{rec.user_compact_text}<|im_end|>\n")
            think_body = f"\n{rec.assistant_reasoning}\n" if rec.assistant_reasoning else "\n\n"
            parts.append(f"<|im_start|>assistant\n<think>{think_body}</think>\n\n{rec.assistant_text}<|im_end|>\n")

        self._prompt_prefix = "".join(parts)
        self._active_images = new_imgs
        self._active_uuids = new_uuids
        self.last_compacted_turn = t
        return True

    def append_turn(self, record: VisualTurnRecord) -> None:
        """Append a completed turn to both the full record and the incremental prompt prefix."""
        self.turns.append(record)
        self._active_images.extend(record.images)
        self._active_uuids.extend(record.image_uuids)
        think_body = f"\n{record.assistant_reasoning}\n" if record.assistant_reasoning else "\n\n"
        self._prompt_prefix = (
            f"{self._prompt_prefix}"
            f"<|im_start|>user\n{record.user_full_text}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>{think_body}</think>\n\n{record.assistant_text}<|im_end|>\n"
        )
