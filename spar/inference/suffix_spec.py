"""Zero-weight online episode suffix-tree speculator & anchored vision compaction (SPAR Section 4.1).

Over 70% of structured JSON tokens (keys, brackets, delimiters, zero rotations) repeat
identically across consecutive robot control turns. Maintaining a lightweight online
n-gram/suffix index over the current episode lets the serving engine draft multi-token
spans with zero auxiliary model weights and verify them in a single exact parallel pass.

Simultaneously, anchored periodic vision compaction (``M = 8, W = 6``) bounds active
multi-camera visual history below 15K tokens across 40--180+ turn episodes while keeping
the Turn-0 global goal frame and the latest ``W = 6`` frames intact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


class EpisodeSuffixDrafter:
    """Zero-weight online suffix matcher for exact multi-token JSON speculative decoding."""

    def __init__(self, max_context: int = 12, min_context: int = 1) -> None:
        if min_context < 1 or max_context < min_context:
            raise ValueError("Require 1 <= min_context <= max_context")
        self.max_context = max_context
        self.min_context = min_context
        self._history: list[int] = []

    def reset(self) -> None:
        self._history.clear()

    def observe(self, token_ids: Sequence[int]) -> None:
        """Append accepted token IDs from a completed turn into the episode suffix buffer."""
        self._history.extend(int(t) for t in token_ids)

    def draft(self, prefix: Sequence[int], max_draft_tokens: int = 8) -> list[int]:
        """Draft up to ``max_draft_tokens`` following the longest recent suffix match.

        Searches the episode buffer from most recent to oldest so newly adapted schema keys
        and repeated coordinate templates are proposed first with exact mathematical safety.
        """
        if max_draft_tokens <= 0 or not prefix or not self._history:
            return []

        hist = self._history
        hist_len = len(hist)
        max_k = min(self.max_context, len(prefix), hist_len - 1)

        for k in range(max_k, self.min_context - 1, -1):
            pattern = tuple(int(t) for t in prefix[-k:])
            # Scan backwards for the most recent occurrence with at least 1 continuation token
            for pos in range(hist_len - k - 1, -1, -1):
                if tuple(hist[pos : pos + k]) == pattern:
                    start = pos + k
                    end = min(hist_len, start + max_draft_tokens)
                    return list(hist[start:end])
        return []


@dataclass(frozen=True)
class AnchoredCompactionConfig:
    """Anchored periodic vision compaction schedule (SPAR Section 4.1, M=8, W=6)."""

    period_m: int = 8
    recent_window_w: int = 6
    keep_turn_zero: bool = True


def should_compact_history(
    turn_idx: int,
    cfg: AnchoredCompactionConfig | None = None,
) -> bool:
    """Return True on periodic compaction boundaries ``M, 2M, 3M, ...`` past the recent window."""
    cfg = cfg or AnchoredCompactionConfig()
    return turn_idx > cfg.recent_window_w and (turn_idx % cfg.period_m == 0)


def select_retained_visual_turns(
    total_turns: int,
    cfg: AnchoredCompactionConfig | None = None,
) -> list[int]:
    """Return sorted turn indices whose RGB camera frames remain active after compaction.

    Retains Turn 0 (global initial goal anchor) and the latest ``W = 6`` turns while
    evicting intermediate image tokens (keeping their lightweight JSON state-action text).
    """
    cfg = cfg or AnchoredCompactionConfig()
    if total_turns <= 0:
        return []
    retained: set[int] = set()
    if cfg.keep_turn_zero:
        retained.add(0)
    window_start = max(0, total_turns - cfg.recent_window_w)
    for t in range(window_start, total_turns):
        retained.add(t)
    return sorted(retained)
