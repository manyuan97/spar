"""Unit tests for the CUA protocol, 4-stage physical setpoint tokenizer, and CPT packing."""
from __future__ import annotations

import math

import numpy as np

from spar.data_engine import (
    EpisodeTurn,
    TokenizerConfig,
    build_kinematic_short_cot,
    detect_schmitt_gripper_events,
    format_episode_conversation,
    segment_trajectory_to_setpoints,
    unwrap_so3_euler_sequence,
)
from spar.protocol import (
    RobotPartSpec,
    build_assistant_turn_text,
    build_bpe_safe_json_prefill,
    parse_action_json,
)
from spar.training import StepStratifiedSchedule, bucket_image_resolution, pack_sequences_bfd


def test_so3_dual_branch_unwrapping_removes_double_cover_jump() -> None:
    """Equivalent (r + pi, pi - p, y + pi) representation flip must unwrap smoothly."""
    t_steps = 20
    smooth = np.stack(
        [
            np.linspace(-0.2, 0.2, t_steps),
            np.linspace(0.1, 0.4, t_steps),
            np.linspace(-0.1, 0.3, t_steps),
        ],
        axis=1,
    )
    corrupted = smooth.copy()
    # Inject Euler double-cover flip on second half
    corrupted[10:, 0] += math.pi
    corrupted[10:, 1] = math.pi - corrupted[10:, 1]
    corrupted[10:, 2] += math.pi

    unwrapped = unwrap_so3_euler_sequence(corrupted)
    max_step = float(np.max(np.abs(np.diff(unwrapped, axis=0))))
    assert max_step < 0.1, f"Spurious Euler jump not eliminated: max_step={max_step}"


def test_schmitt_gripper_backdating_and_segmentation() -> None:
    """Schmitt trigger detects decisive grasp close and backdates to mechanical onset."""
    # Open at 8.0 cm for 15 frames, closes linearly from frame 15 to 25 down to 1.0 cm, holds
    grip = np.concatenate([np.full(15, 8.0), np.linspace(8.0, 1.0, 11)[1:], np.full(10, 1.0)])
    events = detect_schmitt_gripper_events(grip, high_thresh_cm=1.2, low_thresh_cm=0.25, onset_vel_cm=0.1)
    assert len(events) >= 1
    assert 14 <= events[0] <= 16

    # Straight linear reach + stationary tail -> compressed cleanly
    n = len(grip)
    pos = np.zeros((n, 3))
    pos[:15, 0] = np.linspace(0.0, 12.0, 15)
    pos[15:, 0] = 12.0
    eul = np.zeros((n, 3))
    segs = segment_trajectory_to_setpoints(pos, eul, grip, TokenizerConfig())
    assert 2 <= len(segs) < n // 2
    assert segs[0].start_idx == 0 and segs[-1].end_idx == n - 1


def test_bpe_safe_prefill_and_action_json_roundtrip() -> None:
    """BPE-safe prefill must end strictly at ':' with zero trailing space and parse cleanly."""
    prefill = build_bpe_safe_json_prefill("left_arm", "x")
    assert prefill.endswith('{"left_arm": {"x":')
    assert not prefill.endswith(" ")

    delta = {
        "left_arm": {"x": -4.2, "y": 1.5, "z": -0.8, "roll": 0.0, "pitch": 0.05, "yaw": -0.12},
        "left_gripper": {"width": -5.5},
    }
    text = build_assistant_turn_text(delta, thought=build_kinematic_short_cot(delta, "Approach cup"))
    parsed = parse_action_json(text)
    assert parsed["left_arm"]["x"] == -4.2
    assert parsed["left_gripper"]["width"] == -5.5

    conv = format_episode_conversation(
        task_instruction="Pick up the cup",
        parts=[RobotPartSpec("left_arm", "6-DoF"), RobotPartSpec("left_gripper", "width")],
        cameras={"head": "overhead", "left_wrist": "wrist"},
        turns=[EpisodeTurn(measured_state=delta, delta_action=delta, camera_names=("head", "left_wrist"))],
        use_think=False,
    )
    assert len(conv) == 3
    assert "<think>\n\n</think>" in str(conv[2]["content"])


def test_cpt_bfd_packing_bucketing_and_stratification() -> None:
    """Verify BFD 16K packing efficiency, 32x32 ViT snapping, and 35/65 step ratio."""
    lengths = [6000, 5000, 4000, 3500, 2000, 1500, 1000, 9000]
    bins = pack_sequences_bfd(lengths, max_seq_len=16384)
    assert len(bins) == 2
    assert sum(b.total_tokens for b in bins) == sum(lengths)

    w, h = bucket_image_resolution(640, 480, max_pixels=262_144, patch_multiple=32)
    assert w % 32 == 0 and h % 32 == 0
    assert w * h <= 262_144
    assert abs((w / h) - (640 / 480)) < 0.15

    sched = StepStratifiedSchedule(robot_ratio=0.35)
    domains = [sched.domain_for_step(s) for s in range(100)]
    assert domains.count("robot") == 35
    assert domains.count("vlm") == 65
