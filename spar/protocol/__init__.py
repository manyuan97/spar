"""Canonical CUA-style multi-turn prompt protocol & BPE-safe JSON formatting for SPAR."""

from .prompt import (
    DEFAULT_COORDINATE_CONVENTION,
    NON_THINK_PREFIX_SINGLE_ARM,
    NON_THINK_PREFIX_BIMANUAL,
    RobotPartSpec,
    build_system_prompt,
    build_user_turn_text,
    build_assistant_turn_text,
    build_bpe_safe_json_prefill,
    parse_action_json,
)

__all__ = [
    "DEFAULT_COORDINATE_CONVENTION",
    "NON_THINK_PREFIX_SINGLE_ARM",
    "NON_THINK_PREFIX_BIMANUAL",
    "RobotPartSpec",
    "build_system_prompt",
    "build_user_turn_text",
    "build_assistant_turn_text",
    "build_bpe_safe_json_prefill",
    "parse_action_json",
]
