"""Compact kinematic CoT (~22 tokens/turn) & multi-turn episode conversation formatter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from spar.protocol.prompt import (
    RobotPartSpec,
    build_assistant_turn_text,
    build_system_prompt,
    build_user_turn_text,
)


@dataclass(frozen=True)
class EpisodeTurn:
    """Single closed-loop interaction turn in a SPAR multi-turn trajectory."""

    measured_state: Mapping[str, Mapping[str, float]]
    delta_action: Mapping[str, Mapping[str, float]]
    camera_names: Sequence[str]
    phase_label: str = ""
    thought: str | None = None
    mask_loss: bool = False


def build_kinematic_short_cot(
    delta_action: Mapping[str, Mapping[str, float]],
    phase_label: str = "",
) -> str:
    """Generate a compact kinematic chain-of-thought (~15--25 tokens) from setpoint deltas.

    SPAR Section 5.2 demonstrates that compact kinematic CoT outperforms verbose 200+ token
    spatial reasoning by +12--25 pp while cutting decode latency by 4--6x.
    """
    clauses: list[str] = []
    if phase_label:
        clauses.append(phase_label.strip().rstrip("."))

    for part, fields in delta_action.items():
        if "width" in fields:
            dw = float(fields["width"])
            if dw > 0.2:
                clauses.append(f"open {part} (+{dw:.1f}cm)")
            elif dw < -0.2:
                clauses.append(f"close {part} ({dw:.1f}cm)")
            continue

        moves: list[str] = []
        dx, dy, dz = float(fields.get("x", 0.0)), float(fields.get("y", 0.0)), float(fields.get("z", 0.0))
        if abs(dx) >= 0.3:
            moves.append(f"{'fwd' if dx > 0 else 'back'} {abs(dx):.1f}cm")
        if abs(dy) >= 0.3:
            moves.append(f"{'left' if dy > 0 else 'right'} {abs(dy):.1f}cm")
        if abs(dz) >= 0.3:
            moves.append(f"{'up' if dz > 0 else 'down'} {abs(dz):.1f}cm")
        if moves:
            clauses.append(f"{part}: {', '.join(moves)}")

    if not clauses:
        return "Hold pose and confirm completion."
    return "; ".join(clauses) + "."


def format_episode_conversation(
    task_instruction: str,
    parts: Sequence[RobotPartSpec],
    cameras: Mapping[str, str],
    turns: Sequence[EpisodeTurn],
    use_think: bool = True,
) -> list[dict[str, object]]:
    """Build an OpenAI/Qwen3.5-compatible multi-turn message list for CPT or Co-SFT.

    Supports both Think mode (compact kinematic CoT inside ``<think>...</think>``) and
    zero-CoT Fast mode (empty ``<think>\\n\\n</think>``), while preserving loss-mask flags
    for recovery/stalled-history replay turns (SPAR Section 3.2).
    """
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": build_system_prompt(task_instruction, parts, cameras),
            "loss_mask": False,
        }
    ]

    for turn in turns:
        messages.append(
            {
                "role": "user",
                "content": build_user_turn_text(turn.measured_state, turn.camera_names),
                "loss_mask": False,
            }
        )
        if use_think:
            thought = (
                turn.thought
                if turn.thought is not None
                else build_kinematic_short_cot(turn.delta_action, turn.phase_label)
            )
        else:
            thought = None

        messages.append(
            {
                "role": "assistant",
                "content": build_assistant_turn_text(turn.delta_action, thought=thought),
                "loss_mask": not turn.mask_loss,
            }
        )

    return messages
