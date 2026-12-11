"""Unit tests for zero-weight episode suffix speculation and anchored vision compaction."""
from __future__ import annotations

from spar.inference import (
    AnchoredCompactionConfig,
    EpisodeSuffixDrafter,
    select_retained_visual_turns,
    should_compact_history,
)


def test_episode_suffix_drafter_predicts_repeated_json_structure() -> None:
    """Online suffix drafter predicts repeated JSON delimiters from prior turns with zero weights."""
    drafter = EpisodeSuffixDrafter(max_context=8)
    turn1 = [101, 202, 303, 404, 505, 606, 707, 808]
    drafter.observe(turn1)

    draft = drafter.draft(prefix=[999, 202, 303], max_draft_tokens=4)
    assert draft == [404, 505, 606, 707]

    # Most recent occurrence wins when updated across turns
    turn2 = [202, 303, 911, 922, 933]
    drafter.observe(turn2)
    draft2 = drafter.draft(prefix=[202, 303], max_draft_tokens=3)
    assert draft2 == [911, 922, 933]


def test_anchored_periodic_vision_compaction_schedule() -> None:
    """Compaction triggers every M=8 turns while keeping Turn 0 and latest W=6 visual turns."""
    cfg = AnchoredCompactionConfig(period_m=8, recent_window_w=6, keep_turn_zero=True)
    assert should_compact_history(6, cfg) is False
    assert should_compact_history(8, cfg) is True
    assert should_compact_history(15, cfg) is False
    assert should_compact_history(16, cfg) is True

    retained = select_retained_visual_turns(total_turns=40, cfg=cfg)
    assert retained == [0, 34, 35, 36, 37, 38, 39]
    assert len(retained) == 7
