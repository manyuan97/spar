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


_DEFAULT_SYSTEM_PROMPT_TEMPLATE = """\
You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn, you receive:
- The measured value of every part's quantities, as JSON.
- The current camera images.

## ACTION

Respond with a change for every part and every quantity, in the same JSON structure. A value is added to the part's current value, so 0 means no change.

The robot's controller tries to reach the target pose smoothly, and stops when it gets there, gets stuck, or times out. You only choose the next target, not how the controller gets there.

## EXECUTION

After your action executes, you receive the new measured state and new camera images. Continue until the task is complete.

## RESPONSE FORMAT

End your response with one json block containing the next action.

## ENVIRONMENT

{environment}

## TASK

{instruction}"""

DEFAULT_TURN_REMINDER = (
    "The current camera frames follow. End your response with one json block containing the next action."
)


def build_system_prompt(
    task_instruction: str,
    parts: Sequence[RobotPartSpec],
    cameras: Mapping[str, str],
    environment_prompt: str | None = None,
) -> str:
    """Build the canonical SPAR system prompt aligned with trained checkpoints and ``edge_engine.py``."""
    if environment_prompt is not None and environment_prompt.strip():
        env_text = environment_prompt.strip()
    else:
        part_lines = "\n".join(
            f"- {p.name}: {p.description}" if p.description else f"- {p.name}" for p in parts
        )
        cam_lines = "\n".join(f"- {k}: {v}" for k, v in cameras.items())
        env_text = "\n".join(x for x in (part_lines, cam_lines) if x)
    return _DEFAULT_SYSTEM_PROMPT_TEMPLATE.format(
        environment=env_text,
        instruction=task_instruction.strip(),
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
    *,
    include_camera_tags: bool = True,
) -> str:
    """Format a user observation turn matching trained checkpoints (bare JSON state + reminder)."""
    state_json = json.dumps(_round_state_dict(measured_state), separators=(", ", ": "))
    base = f"{state_json}\n\n{DEFAULT_TURN_REMINDER}"
    if include_camera_tags and camera_names:
        cam_tags = "".join(f"[{name}]" for name in camera_names)
        return f"{base}{cam_tags}"
    return base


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
