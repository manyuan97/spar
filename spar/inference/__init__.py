"""Real-time edge inference algorithms: zero-weight suffix speculation, vision compaction, and action engines."""

from .edge_engine import (
    CANONICAL_SYSTEM_PROMPT_TEMPLATE,
    DEFAULT_TURN_REMINDER,
    OpenAIVLLMActionClient,
    build_bpe_safe_json_header,
    encode_rgb_data_url,
    format_robot_system_prompt,
    parse_and_validate_action,
    round_display_state,
)
from .suffix_spec import (
    AnchoredCompactionConfig,
    EpisodeSuffixDrafter,
    select_retained_visual_turns,
    should_compact_history,
)

__all__ = [
    "AnchoredCompactionConfig",
    "CANONICAL_SYSTEM_PROMPT_TEMPLATE",
    "DEFAULT_TURN_REMINDER",
    "EpisodeSuffixDrafter",
    "OpenAIVLLMActionClient",
    "build_bpe_safe_json_header",
    "encode_rgb_data_url",
    "format_robot_system_prompt",
    "parse_and_validate_action",
    "round_display_state",
    "select_retained_visual_turns",
    "should_compact_history",
]
