"""Canonical harness-free CUA-style multi-turn robot control protocol (SPAR Section 2.1 & Appendix B).

Unifies 7-DoF single-arm and 14-DoF dual-arm embodiments inside an unmodified autoregressive VLM:
  - Right-handed base frame: +x forward, +y left, +z up (positions in cm rounded to 0.1 cm;
    Euler angles in rad rounded to 0.01 rad; gripper widths in cm, + open / - close).
  - Dual reasoning mode: optional ``<think>...</think>`` compact kinematic CoT in Think mode,
    or empty ``<think>\\n\\n</think>`` in zero-CoT Fast (Non-Think) mode.
  - BPE-safe header prefill: stops strictly at the opening coordinate colon without trailing
    whitespace so single-token negative numbers (e.g., ``' -'``) tokenize identically to training.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

DEFAULT_COORDINATE_CONVENTION = (
    "right-handed base frame: +x forward, +y left, +z up; units: cm, rad"
)

NON_THINK_PREFIX_SINGLE_ARM = '<think>\n\n</think>\n```json\n{"arm": {"x":'
NON_THINK_PREFIX_BIMANUAL = '<think>\n\n</think>\n```json\n{"left_arm": {"x":'

_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class RobotPartSpec:
    """Specification of a controllable kinematic part in the ENVIRONMENT contract."""

    name: str
    description: str


def build_system_prompt(
    task_instruction: str,
    parts: Sequence[RobotPartSpec],
    cameras: Mapping[str, str],
) -> str:
    """Build the canonical SPAR system prompt (Appendix B)."""
    part_str = ", ".join(f"{p.name} ({p.description})" if p.description else p.name for p in parts)
    cam_str = "; ".join(f"[{k}] {v}" for k, v in cameras.items())
    return (
        "You are controlling a robot in an interactive environment. "
        "At each step you observe the robot's current measured physical quantities and camera images, "
        "and output the next relative setpoint changes as a single ```json ... ``` block.\n"
        "ENVIRONMENT:\n"
        f"- Robot parts: {part_str}.\n"
        f"- Cameras: {cam_str}.\n"
        f"- Task: {task_instruction}"
    )


def _round_state_dict(state: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float | int]]:
    """Round measured poses to 0.1 cm (translation/width) and 0.01 rad (Euler angles)."""
    rounded: dict[str, dict[str, float | int]] = {}
    for part, fields in state.items():
        part_out: dict[str, float | int] = {}
        for k, v in fields.items():
            digits = 2 if k in ("roll", "pitch", "yaw") else 1
            val = round(float(v), digits)
            if abs(val) < 1e-9:
                val = 0
            part_out[k] = val
        rounded[part] = part_out
    return rounded


def build_user_turn_text(
    measured_state: Mapping[str, Mapping[str, float]],
    camera_names: Sequence[str],
) -> str:
    """Format a user observation turn pairing rounded JSON EEF state and camera placeholders."""
    state_json = json.dumps(_round_state_dict(measured_state), separators=(", ", ": "))
    cam_tags = " ".join(f"<image:{name}>" for name in camera_names)
    return f"Measured state: {state_json}\nImages: {cam_tags}"


def build_assistant_turn_text(
    delta_action: Mapping[str, Mapping[str, float]],
    thought: str | None = None,
) -> str:
    """Format an assistant response in Think mode (compact kinematic CoT) or zero-CoT Fast mode."""
    action_json = json.dumps(_round_state_dict(delta_action), separators=(", ", ": "))
    if thought is None or not thought.strip():
        think_block = "<think>\n\n</think>"
    else:
        think_block = f"<think>\n{thought.strip()}\n</think>"
    return f"{think_block}\n```json\n{action_json}\n```"


def build_bpe_safe_json_prefill(first_part: str = "left_arm", first_key: str = "x") -> str:
    """Return the deterministic zero-CoT header prefill ending strictly at the opening colon.

    Stopping before trailing whitespace preserves exact BPE negative-number tokenization
    (e.g., Qwen3.5 token ``' -'``) while guaranteeing 100.0% valid JSON output structure.
    """
    return f'<think>\n\n</think>\n```json\n{{"{first_part}": {{"{first_key}":'


def parse_action_json(text: str) -> dict[str, dict[str, float]]:
    """Extract and parse the fenced JSON relative setpoint action emitted by SPAR."""
    match = _JSON_BLOCK_RE.search(text)
    raw = match.group(1) if match else text.strip()
    parsed: Any = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(parsed).__name__}")
    out: dict[str, dict[str, float]] = {}
    for part, fields in parsed.items():
        if not isinstance(fields, dict):
            raise ValueError(f"Expected dict for robot part '{part}', got {type(fields).__name__}")
        out[str(part)] = {str(k): float(v) for k, v in fields.items()}
    return out
