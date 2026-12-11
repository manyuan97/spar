"""Four-stage geometry-preserving physical setpoint tokenizer (SPAR Section 2.2).

Converts high-frequency (20--50 Hz) continuous end-effector trajectories into compact,
executable multi-turn JSON setpoint sequences without adding extra action vocabulary tokens:

  1. **Dual-branch SO(3) Euler unwrapping**: resolves gimbal/double-cover flips between
     ``(r, p, y)`` and the equivalent ``(r + pi, pi - p, y + pi)`` branch (mod 2*pi),
     eliminating spurious ~2*pi orientation spikes.
  2. **Chord- and geodesic-SLERP-bounded greedy segmentation**: greedily extends each
     macro-step while intermediate poses stay within positional chord tolerance and
     orientational geodesic tolerance of the straight/SLERP interpolation, zeroing
     sub-deadband sensor noise.
  3. **Dual-threshold Schmitt-trigger gripper onset backdating**: detects decisive grasp
     open/close transitions with hysteresis and backdates the segment boundary to the
     true mechanical onset frame.
  4. **Stationary-run compression**: collapses redundant consecutive idle segments while
     preserving terminal settling turns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TokenizerConfig:
    """Hyperparameters governing the 4-stage physical setpoint tokenizer."""

    pos_chord_tol_cm: float = 0.6
    rot_geodesic_tol_rad: float = 0.08
    max_step_pos_cm: float = 8.0
    max_step_rot_rad: float = 0.45
    max_frames_per_step: int = 30
    pos_deadband_cm: float = 0.15
    rot_deadband_rad: float = 0.02
    gripper_deadband_cm: float = 0.2
    schmitt_high_cm: float = 1.2
    schmitt_low_cm: float = 0.25
    schmitt_onset_vel_cm: float = 0.08


@dataclass(frozen=True)
class SetpointSegment:
    """Single tokenized macro-step from ``start_idx`` to ``end_idx`` (inclusive)."""

    start_idx: int
    end_idx: int
    delta_pos_cm: tuple[float, float, float]
    delta_euler_rad: tuple[float, float, float]
    delta_gripper_cm: float


def _wrap_to_pi(angle: np.ndarray) -> np.ndarray:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _euler_xyz_to_quat(euler: np.ndarray) -> np.ndarray:
    """Convert intrinsic XYZ Euler angles (roll, pitch, yaw) in rad to unit quaternion [w, x, y, z]."""
    r, p, y = float(euler[0]), float(euler[1]), float(euler[2])
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yq = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.array([w, x, yq, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _quat_geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angle on SO(3) in [0, pi] between two unit quaternions."""
    dot = abs(float(np.dot(q1, q2)))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation on S^3."""
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - t) * q0 + t * q1
        return out / float(np.linalg.norm(out))
    theta_0 = math.acos(min(1.0, dot))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    out = s0 * q0 + s1 * q1
    return out / float(np.linalg.norm(out))


def unwrap_so3_euler_sequence(eulers_rad: np.ndarray) -> np.ndarray:
    """Stage 1: Dual-branch SO(3) Euler unwrapping removing +/-pi double-cover discontinuities.

    For each consecutive frame, evaluates both the primary branch ``(r, p, y)`` and the
    algebraically equivalent double-cover branch ``(r + pi, pi - p, y + pi)``, selecting
    the continuous representative closest in L2 distance to the previous unwrapped angle.
    """
    seq = np.asarray(eulers_rad, dtype=np.float64)
    if seq.ndim != 2 or seq.shape[1] != 3:
        raise ValueError(f"Expected shape (T, 3), got {seq.shape}")
    if len(seq) == 0:
        return seq.copy()

    out = np.empty_like(seq)
    out[0] = _wrap_to_pi(seq[0])
    for t in range(1, len(seq)):
        prev = out[t - 1]
        r, p, y = seq[t]
        cand_a = prev + _wrap_to_pi(np.array([r, p, y]) - prev)
        alt = np.array([r + math.pi, math.pi - p, y + math.pi])
        cand_b = prev + _wrap_to_pi(alt - prev)
        if float(np.linalg.norm(cand_b - prev)) < float(np.linalg.norm(cand_a - prev)):
            out[t] = cand_b
        else:
            out[t] = cand_a
    return out


def detect_schmitt_gripper_events(
    gripper_width_cm: Sequence[float] | np.ndarray,
    high_thresh_cm: float = 1.2,
    low_thresh_cm: float = 0.25,
    onset_vel_cm: float = 0.08,
) -> list[int]:
    """Stage 3: Dual-threshold Schmitt-trigger gripper event detector with onset backdating.

    Identifies decisive open/close transitions whose excursion from the current latch state
    exceeds ``high_thresh_cm``, then backdates the event boundary to the earliest frame where
    monotonic motion in that direction began above ``onset_vel_cm``.
    """
    widths = np.asarray(gripper_width_cm, dtype=np.float64)
    if widths.ndim != 1 or len(widths) < 2:
        return []

    events: list[int] = []
    latch_val = float(widths[0])
    armed = True
    last_event_idx = 0

    for t in range(1, len(widths)):
        diff = float(widths[t] - latch_val)
        if armed and abs(diff) >= high_thresh_cm:
            direction = 1.0 if diff > 0.0 else -1.0
            # Backdate to mechanical onset frame
            onset = t
            while onset > last_event_idx + 1:
                step_vel = direction * float(widths[onset] - widths[onset - 1])
                if step_vel < onset_vel_cm:
                    break
                onset -= 1
            if onset not in events:
                events.append(onset)
            # Also mark completion frame once motion settles
            latch_val = float(widths[t])
            last_event_idx = t
            armed = False
        elif not armed:
            # Re-arm once gripper rate settles below low hysteresis threshold
            step_delta = abs(float(widths[t] - widths[t - 1]))
            if step_delta <= low_thresh_cm:
                latch_val = float(widths[t])
                armed = True

    return sorted(events)


def _segment_within_bounds(
    positions_cm: np.ndarray,
    quats: np.ndarray,
    start: int,
    end: int,
    cfg: TokenizerConfig,
) -> bool:
    """Check chord, geodesic-SLERP, and max-displacement bounds for ``[start, end]``."""
    p0, p1 = positions_cm[start], positions_cm[end]
    if float(np.linalg.norm(p1 - p0)) > cfg.max_step_pos_cm:
        return False
    q0, q1 = quats[start], quats[end]
    if _quat_geodesic_angle(q0, q1) > cfg.max_step_rot_rad:
        return False

    span = end - start
    if span <= 1:
        return True
    chord = p1 - p0
    chord_len_sq = float(np.dot(chord, chord))

    for k in range(start + 1, end):
        alpha = (k - start) / float(span)
        # Positional chord error (perpendicular distance to segment p0->p1)
        if chord_len_sq > 1e-12:
            proj = float(np.dot(positions_cm[k] - p0, chord)) / chord_len_sq
            proj = min(1.0, max(0.0, proj))
            closest = p0 + proj * chord
        else:
            closest = p0
        if float(np.linalg.norm(positions_cm[k] - closest)) > cfg.pos_chord_tol_cm:
            return False

        # Orientational geodesic-SLERP error
        q_interp = _quat_slerp(q0, q1, alpha)
        if _quat_geodesic_angle(quats[k], q_interp) > cfg.rot_geodesic_tol_rad:
            return False

    return True


def segment_trajectory_to_setpoints(
    positions_cm: np.ndarray,
    eulers_rad: np.ndarray,
    gripper_width_cm: np.ndarray,
    cfg: TokenizerConfig | None = None,
) -> list[SetpointSegment]:
    """Run the full 4-stage SPAR physical setpoint tokenization pipeline.

    Args:
        positions_cm: Array of shape ``(T, 3)`` end-effector positions in cm.
        eulers_rad: Array of shape ``(T, 3)`` raw XYZ Euler orientations in rad.
        gripper_width_cm: Array of shape ``(T,)`` gripper opening widths in cm.
        cfg: Optional :class:`TokenizerConfig`.

    Returns:
        List of compressed :class:`SetpointSegment` macro-steps with sub-deadband noise
        zeroed and consecutive stationary turns collapsed.
    """
    cfg = cfg or TokenizerConfig()
    pos = np.asarray(positions_cm, dtype=np.float64)
    eul_raw = np.asarray(eulers_rad, dtype=np.float64)
    grip = np.asarray(gripper_width_cm, dtype=np.float64)

    n = len(pos)
    if n < 2:
        return []
    if pos.shape != (n, 3) or eul_raw.shape != (n, 3) or grip.shape != (n,):
        raise ValueError("Input shapes must be (T, 3), (T, 3), and (T,).")

    # Stage 1: SO(3) dual-branch Euler unwrapping
    eul = unwrap_so3_euler_sequence(eul_raw)
    quats = np.stack([_euler_xyz_to_quat(eul[i]) for i in range(n)], axis=0)

    # Stage 3 pre-detection: mandatory Schmitt gripper onset anchors
    mandatory_splits = set(
        detect_schmitt_gripper_events(
            grip,
            high_thresh_cm=cfg.schmitt_high_cm,
            low_thresh_cm=cfg.schmitt_low_cm,
            onset_vel_cm=cfg.schmitt_onset_vel_cm,
        )
    )

    # Stage 2: Chord- & geodesic-SLERP-bounded greedy segmentation
    raw_segments: list[SetpointSegment] = []
    start = 0
    while start < n - 1:
        max_end = min(n - 1, start + cfg.max_frames_per_step)
        # Never step across a mandatory Schmitt onset anchor
        for anchor in sorted(mandatory_splits):
            if start < anchor < max_end:
                max_end = anchor
                break

        best_end = start + 1
        for cand_end in range(start + 2, max_end + 1):
            if _segment_within_bounds(pos, quats, start, cand_end, cfg):
                best_end = cand_end
            else:
                break

        dpos = pos[best_end] - pos[start]
        deul = eul[best_end] - eul[start]
        dgrip = float(grip[best_end] - grip[start])

        # Sub-deadband zeroing
        dpos = np.where(np.abs(dpos) < cfg.pos_deadband_cm, 0.0, dpos)
        deul = np.where(np.abs(deul) < cfg.rot_deadband_rad, 0.0, deul)
        if abs(dgrip) < cfg.gripper_deadband_cm:
            dgrip = 0.0

        raw_segments.append(
            SetpointSegment(
                start_idx=start,
                end_idx=best_end,
                delta_pos_cm=(round(float(dpos[0]), 1), round(float(dpos[1]), 1), round(float(dpos[2]), 1)),
                delta_euler_rad=(round(float(deul[0]), 2), round(float(deul[1]), 2), round(float(deul[2]), 2)),
                delta_gripper_cm=round(float(dgrip), 1),
            )
        )
        start = best_end

    # Stage 4: Stationary-run compression (collapse consecutive zero-motion turns)
    compressed: list[SetpointSegment] = []
    for seg in raw_segments:
        is_idle = (
            all(v == 0.0 for v in seg.delta_pos_cm)
            and all(v == 0.0 for v in seg.delta_euler_rad)
            and seg.delta_gripper_cm == 0.0
        )
        if is_idle and compressed:
            prev = compressed[-1]
            prev_idle = (
                all(v == 0.0 for v in prev.delta_pos_cm)
                and all(v == 0.0 for v in prev.delta_euler_rad)
                and prev.delta_gripper_cm == 0.0
            )
            if prev_idle:
                # Merge consecutive stationary turns into a single pause marker
                compressed[-1] = SetpointSegment(
                    start_idx=prev.start_idx,
                    end_idx=seg.end_idx,
                    delta_pos_cm=(0.0, 0.0, 0.0),
                    delta_euler_rad=(0.0, 0.0, 0.0),
                    delta_gripper_cm=0.0,
                )
                continue
        compressed.append(seg)

    return compressed
