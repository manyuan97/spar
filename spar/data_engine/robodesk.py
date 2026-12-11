"""LeRobot v2.1 / RoboDesk adapter and 4-task CPT builder (SPAR Section 2.2 & 3.1).

Converts single-arm (10D) and dual-arm (20D) LeRobot/RoboDesk episodes into SPAR's
four Stage-1 Continual Pre-Training (CPT) task families:
  1. Subtask Multi-Turn Control (``subtask_multiturn`` / ``rot_multiturn``)
  2. Visual Inverse Dynamics Modeling (``idm``)
  3. Multi-Step Waypoint Planning (``multistep_waypoints``)
  4. Calibrated 2D-3D Pose Grounding (``grounding_2d3d``)

All physical quantities follow the canonical SPAR base-frame convention:
  - Right-handed robot base frame (+x forward, +y left, +z up)
  - Positions in centimeters (rounded to 0.1 cm), fixed-axis XYZ Euler angles in radians
    (rounded to 0.01 rad), gripper opening width in centimeters (0 closed, open_width_cm open).
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spar.data_engine.conversation import build_kinematic_short_cot
from spar.protocol.prompt import (
    RobotPartSpec,
    build_assistant_turn_text,
    build_system_prompt,
    parse_action_json,
)

POSE_QUANTITIES: tuple[str, ...] = ("x", "y", "z", "roll", "pitch", "yaw")
WIDTH_QUANTITIES: tuple[str, ...] = ("width",)
DEFAULT_OPEN_WIDTH_CM: float = 8.0
GRIP_HOLD_TOL_CM: float = 0.15

DEFAULT_ROBODESC_REPO = "MeituanRobotics/RoboDesk"
DEFAULT_ROBOCOIN_SUBSET = "datasets/robocoin/data/Cobot_Magic_C1/clean_blackboard"
DEFAULT_DROID_SUBSET = "datasets/droid/data/arrange__block"


# ---------------------------------------------------------------------------
# SO(3) rotation, dual-branch Euler unwrapping & Schmitt gripper utilities
# ---------------------------------------------------------------------------


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw about x, y, z: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`rpy_to_matrix` with gimbal-lock fallback at pitch = +/-pi/2."""
    sp = max(-1.0, min(1.0, float(-rot[2, 0])))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-6:
        roll = 0.0
        yaw = math.atan2(-float(rot[0, 1]), float(rot[1, 1]))
    else:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    return roll, pitch, yaw


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalization of 6D rotation ``[col0(3), col1(3)]`` to ``SO(3)``."""
    a1 = np.asarray(r6[:3], dtype=np.float64)
    n1 = float(np.linalg.norm(a1))
    a1 = a1 / n1 if n1 > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b2 = np.asarray(r6[3:6], dtype=np.float64)
    a2 = b2 - float(np.dot(a1, b2)) * a1
    n2 = float(np.linalg.norm(a2))
    if n2 > 1e-8:
        a2 = a2 / n2
    else:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(a1[0]) < 0.9 else np.array([1.0, 0.0, 0.0])
        a2 = fallback - float(np.dot(a1, fallback)) * a1
        a2 = a2 / float(np.linalg.norm(a2))
    a3 = np.cross(a1, a2)
    return np.stack([a1, a2, a3], axis=1)


def rot_z(theta_rad: float) -> np.ndarray:
    """Rotation matrix about base +z axis by ``theta_rad``."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    """Geodesic angle (rad) in ``[0, pi]`` between two ``3x3`` rotation matrices."""
    cosine = (float(np.trace(first.T @ second)) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, cosine)))


def slerp_matrix(start: np.ndarray, goal: np.ndarray, fraction: float) -> np.ndarray:
    """Orientation ``fraction`` along the shortest geodesic arc from ``start`` to ``goal``."""
    relative = start.T @ goal
    angle = rotation_angle(start, goal)
    if angle < 1e-9:
        return start.copy()
    if math.pi - angle < 1e-6:
        symmetric = (relative + np.eye(3)) / 2.0
        col = int(np.argmax(np.diag(symmetric)))
        axis = symmetric[:, col] / math.sqrt(max(float(symmetric[col, col]), 1e-12))
    else:
        axis = np.array(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ],
            dtype=np.float64,
        )
        axis = axis / (2.0 * math.sin(angle))
    skew = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    turn = fraction * angle
    return start @ (np.eye(3) + math.sin(turn) * skew + (1.0 - math.cos(turn)) * (skew @ skew))


def wrap_angle(angle: float) -> float:
    """Wrap scalar angle into ``[-pi, pi)``."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def compact_rpy_delta(start: Sequence[float], end: Sequence[float]) -> tuple[float, float, float]:
    """Dual-branch SO(3) Euler delta eliminating +/-pi double-cover discontinuities.

    Evaluates both ``(r, p, y)`` and the algebraically equivalent ``(r + pi, pi - p, y + pi)``
    representative of ``end``, selecting the minimum-norm wrapped delta from ``start``.
    """
    roll, pitch, yaw = float(end[0]), float(end[1]), float(end[2])
    alternate = (roll + math.pi, math.pi - pitch, yaw + math.pi)
    candidates = [
        tuple(wrap_angle(b - float(a)) for a, b in zip(start, finish))
        for finish in ((roll, pitch, yaw), alternate)
    ]
    best = min(candidates, key=lambda deltas: sum(d * d for d in deltas))
    return float(best[0]), float(best[1]), float(best[2])


def debounced_open_commands(
    opening: np.ndarray,
    timestamps: np.ndarray,
    *,
    open_thresh: float = 0.65,
    close_thresh: float = 0.35,
    min_hold_s: float = 0.35,
    onset_margin: float = 0.06,
    max_lookback_s: float = 1.5,
) -> np.ndarray:
    """Convert normalized gripper opening in ``[0, 1]`` (1=open, 0=closed) to onset-backdated booleans.

    Applies a dual-threshold Schmitt trigger + minimum dwell-time blip filter, then backdates
    each surviving transition edge to physical finger motion onset within ``max_lookback_s``.
    """
    arr = np.asarray(opening, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.float64)
    n = len(arr)
    cmds = np.empty(n, dtype=bool)
    if n == 0:
        return cmds

    state = bool(arr[0] >= 0.5)
    cmds[0] = state
    for i in range(1, n):
        if state and arr[i] <= close_thresh:
            state = False
        elif not state and arr[i] >= open_thresh:
            state = True
        cmds[i] = state

    if n > 2 and min_hold_s > 0.0:
        changed = True
        while changed:
            changed = False
            edges = [0, *(np.flatnonzero(np.diff(cmds.astype(np.int8))) + 1).tolist(), n]
            if len(edges) <= 2:
                break
            for i in range(1, len(edges) - 1):
                s, e = edges[i], edges[i + 1]
                dur = float(ts[min(e - 1, n - 1)] - ts[s])
                if dur < min_hold_s:
                    cmds[s:e] = cmds[s - 1]
                    changed = True
                    break

    edges = (np.flatnonzero(np.diff(cmds.astype(np.int8))) + 1).tolist()
    prev_bound = 0
    for edge in edges:
        target_open = bool(cmds[edge])
        lo = prev_bound
        t_cut = float(ts[edge]) - max_lookback_s
        while lo < edge and float(ts[lo]) < t_cut:
            lo += 1
        seg = arr[lo : edge + 1]
        if target_open:
            floor_val = float(np.min(seg))
            k = edge
            while k > lo and arr[k - 1] < arr[k] + 0.02 and arr[k - 1] > floor_val + onset_margin:
                k -= 1
            if k > lo and arr[k] - arr[k - 1] > 0.02:
                k -= 1
        else:
            ceil_val = float(np.max(seg))
            k = edge
            while k > lo and arr[k - 1] > arr[k] - 0.02 and arr[k - 1] < ceil_val - onset_margin:
                k -= 1
            if k > lo and arr[k - 1] - arr[k] > 0.02:
                k -= 1
        onset = max(prev_bound + 1, k)
        if onset < edge:
            cmds[onset:edge] = target_open
        prev_bound = edge

    return cmds


# ---------------------------------------------------------------------------
# Multi-arm 4-stage setpoint segmentation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiArmLabelConfig:
    """Configuration for single- or multi-arm 4-stage setpoint segmentation."""

    chord_tol_cm: float = 0.8
    chord_tol_rad: float = 0.10
    max_step_cm: float = 10.0
    max_step_rad: float = 1.5
    idle_cm: float = 1.0
    idle_rad: float = 0.05
    settle_cm: float = 0.05
    settle_s: float = 0.12
    max_settle_s: float = 2.0


@dataclass(frozen=True)
class MultiArmDemo:
    """Episode trajectory in unrounded per-part physical quantities."""

    quantities: Sequence[dict[str, dict[str, float]]]
    open_commands: dict[str, np.ndarray]
    timestamps: np.ndarray


@dataclass(frozen=True)
class MultiArmStep:
    """One tokenized macro-step from ``frame`` to ``next_frame``."""

    frame: int
    next_frame: int
    arm_targets: dict[str, dict[str, float] | None]
    gripper_opens: dict[str, bool | None]

    @property
    def is_gripper_step(self) -> bool:
        return any(val is not None for val in self.gripper_opens.values())


def _pose_of(quantities: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    pos = np.array([quantities[k] for k in POSE_QUANTITIES[:3]], dtype=np.float64)
    rot = rpy_to_matrix([quantities[k] for k in POSE_QUANTITIES[3:]])
    return pos, rot


def _chord_and_slerp_error(positions: np.ndarray, frames: Sequence[np.ndarray]) -> tuple[float, float]:
    """Max positional chord error (cm) and orientational SLERP error (rad) over a window."""
    start, goal = positions[0], positions[-1]
    chord = goal - start
    length_sq = float(np.dot(chord, chord))
    if length_sq > 1e-12:
        fracs = np.clip((positions - start) @ chord / length_sq, 0.0, 1.0)
    else:
        fracs = np.zeros(len(positions), dtype=np.float64)
    dist = float(np.max(np.linalg.norm(positions - (start + fracs[:, None] * chord), axis=1)))

    angle = rotation_angle(frames[0], frames[-1])
    turn = 0.0
    for frame in frames[1:-1]:
        frac = min(1.0, rotation_angle(frames[0], frame) / angle) if angle > 1e-9 else 0.0
        turn = max(turn, rotation_angle(slerp_matrix(frames[0], frames[-1], frac), frame))
    return dist, turn


class MultiArmSetpointLabeler:
    """Four-stage geometry-preserving setpoint labeler supporting 1-arm and 2-arm embodiments."""

    def __init__(
        self,
        arms: Sequence[str],
        grippers: Sequence[str],
        config: MultiArmLabelConfig | None = None,
    ) -> None:
        self.arms = tuple(arms)
        self.grippers = tuple(grippers)
        self.config = config or MultiArmLabelConfig()

    def steps(self, demo: MultiArmDemo) -> list[MultiArmStep]:
        frame_n = len(demo.quantities)
        if frame_n < 2:
            return []
        poses = {arm: [_pose_of(f[arm]) for f in demo.quantities] for arm in self.arms}
        positions = {arm: np.stack([p[0] for p in poses[arm]]) for arm in self.arms}
        frames = {arm: [p[1] for p in poses[arm]] for arm in self.arms}

        events = sorted(
            {
                int(idx)
                for gripper in self.grippers
                for idx in np.flatnonzero(np.diff(demo.open_commands[gripper].astype(np.int8))) + 1
            }
        )

        out: list[MultiArmStep] = []
        frame = 0
        for event in [*events, frame_n - 1]:
            while frame < event:
                next_frame = self._arm_step_end(positions, frames, frame, event)
                targets = self._arm_targets(demo, positions, frames, frame, next_frame)
                if any(t is not None for t in targets.values()):
                    out.append(MultiArmStep(frame, next_frame, targets, dict.fromkeys(self.grippers)))
                frame = next_frame
            if event == frame_n - 1 and event not in events:
                break

            changed = [
                g
                for g in self.grippers
                if bool(demo.open_commands[g][event]) != bool(demo.open_commands[g][event - 1])
            ]
            following = next((idx for idx in events if idx > event), frame_n - 1)
            settle_frame = self._settle_frame(demo, changed, event, following)
            next_frame = self._arm_step_end(positions, frames, frame, settle_frame) if settle_frame > frame else frame
            opens = {
                g: bool(demo.open_commands[g][event]) if g in changed else None
                for g in self.grippers
            }
            out.append(MultiArmStep(frame, next_frame, self._arm_targets(demo, positions, frames, frame, next_frame), opens))
            frame = next_frame
        return out

    def _arm_step_end(
        self,
        positions: dict[str, np.ndarray],
        frames: dict[str, list[np.ndarray]],
        frame: int,
        last: int,
    ) -> int:
        cfg = self.config
        best = frame + 1
        for cand in range(frame + 1, last + 1):
            fits = True
            for arm in self.arms:
                window = positions[arm][frame : cand + 1]
                if float(np.linalg.norm(window[-1] - window[0])) > cfg.max_step_cm:
                    fits = False
                elif rotation_angle(frames[arm][frame], frames[arm][cand]) > cfg.max_step_rad:
                    fits = False
                elif cand > frame + 1:
                    dist, turn = _chord_and_slerp_error(window, frames[arm][frame : cand + 1])
                    fits = dist <= cfg.chord_tol_cm and turn <= cfg.chord_tol_rad
                if not fits:
                    break
            if not fits:
                break
            best = cand

        if not self._moves(positions, frames, frame, best):
            best = next((idx for idx in range(best, last + 1) if self._moves(positions, frames, frame, idx)), last)
        return best

    def _moves(
        self,
        positions: dict[str, np.ndarray],
        frames: dict[str, list[np.ndarray]],
        frame: int,
        other: int,
    ) -> bool:
        return any(
            float(np.linalg.norm(positions[arm][other] - positions[arm][frame])) >= self.config.idle_cm
            or rotation_angle(frames[arm][frame], frames[arm][other]) >= self.config.idle_rad
            for arm in self.arms
        )

    def _arm_targets(
        self,
        demo: MultiArmDemo,
        positions: dict[str, np.ndarray],
        frames: dict[str, list[np.ndarray]],
        frame: int,
        next_frame: int,
    ) -> dict[str, dict[str, float] | None]:
        targets: dict[str, dict[str, float] | None] = {}
        for arm in self.arms:
            moved = float(np.linalg.norm(positions[arm][next_frame] - positions[arm][frame]))
            turned = rotation_angle(frames[arm][frame], frames[arm][next_frame])
            still = moved < self.config.idle_cm and turned < self.config.idle_rad
            targets[arm] = None if still else dict(demo.quantities[next_frame][arm])
        return targets

    def _settle_frame(self, demo: MultiArmDemo, grippers: Sequence[str], event: int, last: int) -> int:
        cfg, times = self.config, demo.timestamps
        widths = np.array([[frame[g]["width"] for g in grippers] for frame in demo.quantities], dtype=np.float64)
        still_since: int | None = None
        for idx in range(event + 1, last + 1):
            if float(times[idx] - times[event]) >= cfg.max_settle_s:
                return idx
            if float(np.max(np.abs(widths[idx] - widths[idx - 1]))) < cfg.settle_cm:
                still_since = idx - 1 if still_since is None else still_since
                if float(times[idx] - times[still_since]) >= cfg.settle_s:
                    return idx
            else:
                still_since = None
        return last


def plain_number(value: float) -> float | int:
    """Format scalar without ``-0.0`` and strip ``.0`` from whole numbers."""
    val = float(value) + 0.0
    return int(val) if val.is_integer() else val


def plain_action(action: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float | int]]:
    return {part: {k: plain_number(v) for k, v in fields.items()} for part, fields in action.items()}


def round_state(quantities: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float | int]]:
    rounded: dict[str, dict[str, float | int]] = {}
    for part, values in quantities.items():
        if "x" in values:
            part_d: dict[str, float] = {k: round(float(values[k]), 1) for k in POSE_QUANTITIES[:3]}
            part_d.update({k: round(float(values[k]), 2) for k in POSE_QUANTITIES[3:]})
            rounded[part] = plain_action({"_": part_d})["_"]
        else:
            rounded[part] = {k: plain_number(round(float(v), 1)) for k, v in values.items()}
    return rounded


def action_of_step(
    step: MultiArmStep,
    quantities: Mapping[str, Mapping[str, float]],
    open_widths: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    """Compute rounded incremental setpoint JSON action for a :class:`MultiArmStep`."""
    action: dict[str, dict[str, float]] = {}
    for arm, target in step.arm_targets.items():
        if target is None:
            action[arm] = dict.fromkeys(POSE_QUANTITIES, 0.0)
            continue
        arm_delta = {k: float(round(target[k] - quantities[arm][k], 1)) for k in POSE_QUANTITIES[:3]}
        start_rpy = [quantities[arm][k] for k in POSE_QUANTITIES[3:]]
        end_rpy = [target[k] for k in POSE_QUANTITIES[3:]]
        drpy = compact_rpy_delta(start_rpy, end_rpy)
        arm_delta.update({k: float(round(d, 2)) for k, d in zip(POSE_QUANTITIES[3:], drpy)})
        action[arm] = arm_delta

    for gripper, opens in step.gripper_opens.items():
        width = float(quantities[gripper]["width"])
        if opens is None:
            change = 0.0
        elif opens:
            rem = float(open_widths[gripper]) - width
            change = 0.0 if rem <= GRIP_HOLD_TOL_CM else max(round(rem, 1), 0.1)
        else:
            change = 0.0 if width <= GRIP_HOLD_TOL_CM else -max(round(width, 1), 0.1)
        action[gripper] = {"width": float(change)}
    return action


def is_zero_action(action: Mapping[str, Mapping[str, float]]) -> bool:
    return all(abs(float(v)) < 1e-9 for fields in action.values() for v in fields.values())


def max_arm_step_cm(action: Mapping[str, Mapping[str, float]]) -> float:
    best = 0.0
    for fields in action.values():
        if "x" in fields:
            best = max(best, math.sqrt(fields["x"] ** 2 + fields["y"] ** 2 + fields["z"] ** 2))
    return best


def max_arm_step_rad(action: Mapping[str, Mapping[str, float]]) -> float:
    best = 0.0
    for fields in action.values():
        if "roll" in fields:
            best = max(best, abs(fields["roll"]), abs(fields["pitch"]), abs(fields["yaw"]))
    return best


# ---------------------------------------------------------------------------
# Embodiment metadata, camera projection & LeRobot v2.1 / RoboDesk loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbodimentSpec:
    """Canonical description of a LeRobot/RoboDesk embodiment."""

    source: str
    tag: str
    is_dual: bool
    cameras: tuple[tuple[str, str], ...]
    head_cam_mode: str = "base_bottom"
    has_calibrated_extrinsics: bool = False
    open_width_cm: float = DEFAULT_OPEN_WIDTH_CM


@dataclass
class LoadedRobotEpisode:
    """Parsed and resampled LeRobot v2.1 / RoboDesk episode ready for CPT generation."""

    spec: EmbodimentSpec
    dataset_dir: Path
    episode_index: int
    chunk_name: str
    fps: float
    frame_indices: np.ndarray
    quantities: list[dict[str, dict[str, float]]]
    open_commands: dict[str, np.ndarray]
    timestamps: np.ndarray
    global_instruction: str
    current_instructions: list[str]
    scene_description: str
    extrinsics_b2c: dict[str, np.ndarray]
    intrinsics: dict[str, np.ndarray]
    img_wh: dict[str, tuple[int, int]]
    raw_xyz_m: np.ndarray


def _select_cameras(camera_keys: Sequence[str], is_dual: bool) -> tuple[tuple[str, str], ...]:
    cams = list(camera_keys)
    if not cams:
        return ()
    if any(k.endswith(".ext1") or k.endswith(".ext2") for k in cams):
        out: list[tuple[str, str]] = []
        for alias in ("ext1", "ext2", "wrist"):
            key = f"observation.images.{alias}"
            if key in cams:
                out.append((alias, key))
        if out:
            return tuple(out)

    head_key = next(
        (
            k
            for k in cams
            if any(tok in k for tok in ("head", "cam_high_rgb", "cam_high_left_rgb", "cam_front_rgb"))
            and "right" not in k
        ),
        cams[0],
    )

    def _is_wrist(key: str) -> bool:
        return (
            key != head_key
            and any(tok in key for tok in ("wrist", "hand"))
            and not any(tok in key for tok in ("high", "head", "front"))
        )

    result: list[tuple[str, str]] = [("head", head_key)]
    if is_dual:
        lw = next((k for k in cams if "left" in k and _is_wrist(k)), None)
        rw = next((k for k in cams if "right" in k and _is_wrist(k)), None)
        if lw:
            result.append(("left_wrist", lw))
        if rw:
            result.append(("right_wrist", rw))
    else:
        w = next((k for k in cams if _is_wrist(k)), None)
        if w:
            result.append(("wrist", w))
    return tuple(result)


def infer_embodiment_spec(
    dataset_dir: Path,
    info: Mapping[str, Any] | None = None,
    parquet_columns: Sequence[str] = (),
    source: str = "robodesk",
) -> tuple[EmbodimentSpec, float, dict[str, tuple[int, int]]]:
    """Infer :class:`EmbodimentSpec`, native FPS, and camera ``(W, H)`` from ``meta/info.json``."""
    if info is None:
        info_path = dataset_dir / "meta" / "info.json"
        info = json.loads(info_path.read_text()) if info_path.is_file() else {}

    fps = float(info.get("fps", 30.0))
    features = info.get("features", {})
    state_shape = features.get("observation.state", {}).get("shape", [])
    state_dim = int(state_shape[0]) if state_shape else 20
    is_dual = state_dim >= 14

    cam_keys = [k for k, v in features.items() if k.startswith("observation.images.") or v.get("dtype") == "video"]
    cameras = _select_cameras(cam_keys, is_dual=is_dual)

    img_wh: dict[str, tuple[int, int]] = {}
    for alias, feat_key in cameras:
        finfo = features.get(feat_key, {})
        shape = finfo.get("shape")
        if isinstance(shape, list) and len(shape) >= 2:
            # LeRobot video shape is typically [H, W, 3] or [3, H, W]
            if len(shape) == 3 and shape[2] in (1, 3, 4):
                img_wh[alias] = (int(shape[1]), int(shape[0]))
            elif len(shape) == 3 and shape[0] in (1, 3, 4):
                img_wh[alias] = (int(shape[2]), int(shape[1]))

    col_set = set(parquet_columns) | set(features.keys())
    has_ext = any(c.startswith("camera_extrinsics.") for c in col_set) and any(
        c.startswith("camera_intrinsics.") for c in col_set
    )
    head_mode = "dynamic_ext" if has_ext else "base_bottom"
    tag = str(info.get("robot_type") or dataset_dir.parent.name or "robot")
    spec = EmbodimentSpec(
        source=source,
        tag=tag,
        is_dual=is_dual,
        cameras=cameras,
        head_cam_mode=head_mode,
        has_calibrated_extrinsics=has_ext,
    )
    return spec, fps, img_wh


def _is_valid_extrinsics(mat: np.ndarray) -> bool:
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        return False
    if np.allclose(mat, np.eye(4), atol=1e-4):
        return False
    rot = mat[:3, :3]
    if abs(float(np.linalg.det(rot)) - 1.0) > 0.05:
        return False
    if float(np.linalg.norm(rot.T @ rot - np.eye(3))) > 0.05:
        return False
    return True


def project_point_norm1000(
    p_base_m: np.ndarray,
    extrinsics_b2c: np.ndarray,
    intrinsics: np.ndarray,
    img_w: int = 640,
    img_h: int = 480,
) -> tuple[int, int] | None:
    """Project a 3D base-frame point (m) into normalized ``[0, 1000]`` ``(u, v)`` image coordinates."""
    pc = (extrinsics_b2c @ np.array([p_base_m[0], p_base_m[1], p_base_m[2], 1.0], dtype=np.float64))[:3]
    if pc[2] <= 0.08:
        return None
    k_mat = np.asarray(intrinsics, dtype=np.float64).copy()
    if k_mat[0, 2] > img_w * 0.75:
        k_mat[0, :] *= img_w / 1280.0
    if k_mat[1, 2] > img_h * 0.65:
        k_mat[1, :] *= img_h / 720.0
    uv = k_mat @ (pc / pc[2])
    u, v = float(uv[0]), float(uv[1])
    if not (0.0 <= u < img_w and 0.0 <= v < img_h):
        return None
    return int(round(u / img_w * 1000.0)), int(round(v / img_h * 1000.0))


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("null", "none", "nan") else text


def load_lerobot_episode(
    dataset_dir: Path,
    parquet_path: Path,
    spec: EmbodimentSpec,
    fps: float,
    *,
    rot_z_rad: float = 0.0,
    subsample_hz: float = 15.0,
    img_wh: Mapping[str, tuple[int, int]] | None = None,
) -> LoadedRobotEpisode | None:
    """Load one LeRobot v2.1 / RoboDesk parquet episode into unrounded SPAR quantities."""
    import pyarrow.parquet as pq

    schema_names = set(pq.read_schema(parquet_path).names)
    cols = ["observation.state", "episode_index", "frame_index"]
    for opt in (
        "observation.state.gripper_position",
        "global_instruction",
        "current_instruction",
        "scene_description",
    ):
        if opt in schema_names:
            cols.append(opt)
    if spec.has_calibrated_extrinsics:
        for alias, _ in spec.cameras:
            ec, ic = f"camera_extrinsics.{alias}", f"camera_intrinsics.{alias}"
            if ec in schema_names and ic in schema_names:
                cols.extend([ec, ic])

    table = pq.read_table(parquet_path, columns=cols)
    n_raw = table.num_rows
    if n_raw < 10:
        return None

    st_all = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    expected_dim = 20 if spec.is_dual else 10
    if st_all.ndim != 2 or st_all.shape[1] != expected_dim or not np.isfinite(st_all).all():
        return None

    if "observation.state.gripper_position" in schema_names:
        gr_all = np.asarray(table["observation.state.gripper_position"].to_pylist(), dtype=np.float64)
        if gr_all.ndim == 1:
            gr_all = gr_all[:, None]
    else:
        gr_all = st_all[:, [9, 19]] if spec.is_dual else st_all[:, [9]]
    if not np.isfinite(gr_all).all():
        return None

    stride = max(1, int(round(fps / subsample_hz))) if fps > subsample_hz + 1.0 else 1
    sel = np.arange(0, n_raw, stride, dtype=np.int64)
    if sel[-1] != n_raw - 1:
        sel = np.append(sel, n_raw - 1)
    if len(sel) < 6:
        return None

    st = st_all[sel]
    gr = gr_all[sel]
    frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)[sel]
    timestamps = sel.astype(np.float64) / float(fps)

    # RoboDesk/LeRobot gripper_position uses 0.0 = OPEN, 1.0 = CLOSED -> opening = 1 - raw.
    opening = 1.0 - np.clip(gr, 0.0, 1.0)
    rz = rot_z(rot_z_rad) if abs(rot_z_rad) > 1e-9 else None

    quantities: list[dict[str, dict[str, float]]] = []
    if spec.is_dual:
        for i in range(len(sel)):
            p_l = st[i, 0:3] * 100.0
            r_l = rot6d_to_matrix(st[i, 3:9])
            p_r = st[i, 10:13] * 100.0
            r_r = rot6d_to_matrix(st[i, 13:19])
            if rz is not None:
                p_l, r_l = rz @ p_l, rz @ r_l
                p_r, r_r = rz @ p_r, rz @ r_r
            rl, pl, yl = matrix_to_rpy(r_l)
            rr, pr, yr = matrix_to_rpy(r_r)
            quantities.append(
                {
                    "left_arm": {
                        "x": float(p_l[0]),
                        "y": float(p_l[1]),
                        "z": float(p_l[2]),
                        "roll": rl,
                        "pitch": pl,
                        "yaw": yl,
                    },
                    "right_arm": {
                        "x": float(p_r[0]),
                        "y": float(p_r[1]),
                        "z": float(p_r[2]),
                        "roll": rr,
                        "pitch": pr,
                        "yaw": yr,
                    },
                    "left_gripper": {"width": float(opening[i, 0] * spec.open_width_cm)},
                    "right_gripper": {"width": float(opening[i, 1] * spec.open_width_cm)},
                }
            )
        open_commands = {
            "left_gripper": debounced_open_commands(opening[:, 0], timestamps),
            "right_gripper": debounced_open_commands(opening[:, 1], timestamps),
        }
        raw_xyz_m = np.hstack([st[:, 0:3], st[:, 10:13]])
    else:
        for i in range(len(sel)):
            p = st[i, 0:3] * 100.0
            rot = rot6d_to_matrix(st[i, 3:9])
            if rz is not None:
                p, rot = rz @ p, rz @ rot
            r, pi, y = matrix_to_rpy(rot)
            quantities.append(
                {
                    "arm": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "roll": r, "pitch": pi, "yaw": y},
                    "gripper": {"width": float(opening[i, 0] * spec.open_width_cm)},
                }
            )
        open_commands = {"gripper": debounced_open_commands(opening[:, 0], timestamps)}
        raw_xyz_m = st[:, 0:3]

    g_inst = ""
    if "global_instruction" in schema_names:
        for v in table["global_instruction"].to_pylist():
            g_inst = _clean_text(v)
            if g_inst:
                break
    c_insts = [""] * len(sel)
    if "current_instruction" in schema_names:
        raw_ci = table["current_instruction"].to_pylist()
        c_insts = [_clean_text(raw_ci[int(idx)]) for idx in sel]
    scene_desc = ""
    if "scene_description" in schema_names:
        for v in table["scene_description"].to_pylist():
            scene_desc = _clean_text(v)
            if scene_desc:
                break
    if not g_inst:
        g_inst = next((c for c in c_insts if c), "Complete the tabletop manipulation task.")

    extrinsics_b2c: dict[str, np.ndarray] = {}
    intrinsics: dict[str, np.ndarray] = {}
    if spec.has_calibrated_extrinsics:
        for alias, _ in spec.cameras:
            ec, ic = f"camera_extrinsics.{alias}", f"camera_intrinsics.{alias}"
            if ec in schema_names and ic in schema_names:
                ext_m = np.asarray(table[ec].to_pylist()[0], dtype=np.float64).reshape(4, 4)
                int_m = np.asarray(table[ic].to_pylist()[0], dtype=np.float64).reshape(3, 3)
                if _is_valid_extrinsics(ext_m) and np.isfinite(int_m).all() and int_m[0, 0] > 10.0:
                    extrinsics_b2c[alias] = ext_m
                    intrinsics[alias] = int_m

    ep_idx = int(table["episode_index"].to_pylist()[0])
    return LoadedRobotEpisode(
        spec=spec,
        dataset_dir=dataset_dir,
        episode_index=ep_idx,
        chunk_name=parquet_path.parent.name,
        fps=float(fps),
        frame_indices=frame_indices,
        quantities=quantities,
        open_commands=open_commands,
        timestamps=timestamps,
        global_instruction=g_inst,
        current_instructions=c_insts,
        scene_description=scene_desc,
        extrinsics_b2c=extrinsics_b2c,
        intrinsics=intrinsics,
        img_wh=dict(img_wh or {}),
        raw_xyz_m=raw_xyz_m,
    )


# ---------------------------------------------------------------------------
# 4-Task CPT Builder
# ---------------------------------------------------------------------------


def _direction_word_2d(du: float, dv: float) -> str:
    mag = math.hypot(du, dv)
    if mag < 1e-6:
        return "into/out of the image"
    ang = math.degrees(math.atan2(-dv, du))
    sectors = [
        (-22.5, 22.5, "the right of the image"),
        (22.5, 67.5, "the upper right of the image"),
        (67.5, 112.5, "the top of the image"),
        (112.5, 157.5, "the upper left of the image"),
        (-67.5, -22.5, "the lower right of the image"),
        (-112.5, -67.5, "the bottom of the image"),
        (-157.5, -112.5, "the lower left of the image"),
    ]
    for lo, hi, label in sectors:
        if lo <= ang < hi:
            return label
    return "the left of the image"


def _describe_camera_axes(
    spec: EmbodimentSpec,
    cam_alias: str,
    rot_z_rad: float = 0.0,
    extrinsics_b2c: Mapping[str, np.ndarray] | None = None,
) -> str:
    if cam_alias in ("ext1", "ext2") and extrinsics_b2c and cam_alias in extrinsics_b2c:
        r_eff = extrinsics_b2c[cam_alias][:3, :3] @ rot_z(-rot_z_rad)
        dx = _direction_word_2d(float(r_eff[0, 0]), float(r_eff[1, 0]))
        dy = _direction_word_2d(float(r_eff[0, 1]), float(r_eff[1, 1]))
        dz = _direction_word_2d(float(r_eff[0, 2]), float(r_eff[1, 2]))
        return f"fixed exterior camera; +x points toward {dx}, +y toward {dy}, +z toward {dz}"
    if cam_alias == "head":
        r_plane = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
        rz2 = np.array(
            [[math.cos(-rot_z_rad), -math.sin(-rot_z_rad)], [math.sin(-rot_z_rad), math.cos(-rot_z_rad)]],
            dtype=np.float64,
        )
        m = r_plane @ rz2
        dx = _direction_word_2d(float(m[0, 0]), float(m[1, 0]))
        dy = _direction_word_2d(float(m[0, 1]), float(m[1, 1]))
        return f"fixed overhead/head camera; +x points toward {dx}, +y toward {dy}, +z upward"
    if "wrist" in cam_alias:
        return "wrist camera mounted on the gripper looking toward the fingers and workspace"
    return "exterior workspace camera"


def _parts_for_spec(spec: EmbodimentSpec) -> list[RobotPartSpec]:
    if spec.is_dual:
        return [
            RobotPartSpec("left_arm", "6-DoF EEF pose [x, y, z (cm), roll, pitch, yaw (rad)] in base frame"),
            RobotPartSpec("right_arm", "6-DoF EEF pose [x, y, z (cm), roll, pitch, yaw (rad)] in base frame"),
            RobotPartSpec("left_gripper", f"width in cm (0 closed, {spec.open_width_cm:.1f} open)"),
            RobotPartSpec("right_gripper", f"width in cm (0 closed, {spec.open_width_cm:.1f} open)"),
        ]
    return [
        RobotPartSpec("arm", "6-DoF EEF pose [x, y, z (cm), roll, pitch, yaw (rad)] in base frame"),
        RobotPartSpec("gripper", f"width in cm (0 closed, {spec.open_width_cm:.1f} open)"),
    ]


def _cameras_dict(
    spec: EmbodimentSpec,
    rot_z_rad: float = 0.0,
    extrinsics_b2c: Mapping[str, np.ndarray] | None = None,
) -> dict[str, str]:
    return {
        alias: _describe_camera_axes(spec, alias, rot_z_rad=rot_z_rad, extrinsics_b2c=extrinsics_b2c)
        for alias, _ in spec.cameras
    }


def _video_path(ep: LoadedRobotEpisode, feature_key: str) -> str:
    return str(ep.dataset_dir / "videos" / ep.chunk_name / feature_key / f"episode_{ep.episode_index:06d}.mp4")


def _frame_refs(ep: LoadedRobotEpisode, local_idx: int) -> list[dict[str, Any]]:
    orig_f = int(ep.frame_indices[local_idx])
    refs: list[dict[str, Any]] = []
    for alias, feat_key in ep.spec.cameras:
        ref: dict[str, Any] = {"camera": alias, "mp4": _video_path(ep, feat_key), "frame_index": orig_f}
        wh = ep.img_wh.get(alias)
        if wh is not None:
            ref["src_wh"] = [int(wh[0]), int(wh[1])]
        refs.append(ref)
    return refs


def _image_block(fr: Mapping[str, Any]) -> dict[str, Any]:
    blk: dict[str, Any] = {"type": "image", "mp4": fr["mp4"], "frame_index": fr["frame_index"]}
    if "src_wh" in fr:
        blk["src_wh"] = fr["src_wh"]
    return blk


def label_robot_episode(
    ep: LoadedRobotEpisode,
    *,
    chord_tol_cm: float = 1.2,
    max_step_cm: float = 12.0,
    chord_tol_rad: float = 0.12,
    max_step_rad: float = 1.5,
) -> list[tuple[MultiArmStep, dict[str, dict[str, float]]]]:
    """Segment a loaded LeRobot episode into validated macro Delta-EEF steps."""
    arms = ("left_arm", "right_arm") if ep.spec.is_dual else ("arm",)
    grippers = ("left_gripper", "right_gripper") if ep.spec.is_dual else ("gripper",)
    open_widths = dict.fromkeys(grippers, ep.spec.open_width_cm)
    cfg = MultiArmLabelConfig(
        chord_tol_cm=chord_tol_cm,
        chord_tol_rad=chord_tol_rad,
        max_step_cm=max_step_cm,
        max_step_rad=max_step_rad,
    )
    demo = MultiArmDemo(ep.quantities, ep.open_commands, ep.timestamps)
    raw_steps = MultiArmSetpointLabeler(arms, grippers, cfg).steps(demo)
    clean: list[tuple[MultiArmStep, dict[str, dict[str, float]]]] = []
    for step in raw_steps:
        act = action_of_step(step, ep.quantities[step.frame], open_widths)
        if is_zero_action(act):
            continue
        if max_arm_step_cm(act) > max_step_cm + 2.5 or max_arm_step_rad(act) > max_step_rad + 0.3:
            continue
        clean.append((step, act))
    return clean


def _subtask_windows(
    ep: LoadedRobotEpisode,
    steps: Sequence[tuple[MultiArmStep, dict[str, dict[str, float]]]],
    *,
    min_turns: int = 4,
    max_turns: int = 10,
) -> list[tuple[int, int, str]]:
    """Group labeled steps into kinematically contiguous subtask-aligned windows."""
    if not steps:
        return []
    runs: list[tuple[int, int, str]] = []
    start = 0
    cur_label = ep.current_instructions[steps[0][0].frame] or ep.global_instruction
    for i in range(1, len(steps)):
        lbl = ep.current_instructions[steps[i][0].frame] or ep.global_instruction
        contiguous = steps[i][0].frame == steps[i - 1][0].next_frame
        if lbl != cur_label or not contiguous:
            runs.append((start, i, cur_label))
            start, cur_label = i, lbl
    runs.append((start, len(steps), cur_label))

    windows: list[tuple[int, int, str]] = []
    buf_s, buf_e, buf_lbl = runs[0]
    for s, e, lbl in runs[1:]:
        contiguous_merge = steps[s][0].frame == steps[buf_e - 1][0].next_frame
        if contiguous_merge and (buf_e - buf_s) < min_turns and (e - buf_s) <= max_turns:
            buf_e = e
            buf_lbl = ep.global_instruction
        else:
            windows.append((buf_s, buf_e, buf_lbl))
            buf_s, buf_e, buf_lbl = s, e, lbl
    windows.append((buf_s, buf_e, buf_lbl))

    final: list[tuple[int, int, str]] = []
    for s, e, lbl in windows:
        span = e - s
        if span <= max_turns:
            if span >= 2:
                final.append((s, e, lbl))
        else:
            n_parts = math.ceil(span / max_turns)
            base, rem = divmod(span, n_parts)
            pos = s
            for p_idx in range(n_parts):
                nxt = pos + base + (1 if p_idx < rem else 0)
                if nxt - pos >= 2:
                    final.append((pos, nxt, lbl))
                pos = nxt
    return final


def build_cpt_samples_from_episode(
    ep: LoadedRobotEpisode,
    *,
    rng: random.Random,
    rot_z_rad: float = 0.0,
    max_mt_windows: int = 2,
    max_turns: int = 10,
) -> list[dict[str, Any]]:
    """Build all 4 SPAR Stage-1 CPT task families from one loaded robot episode.

    Tasks generated:
      1. ``subtask_multiturn`` (or ``rot_multiturn`` when ``rot_z_rad != 0``): multi-turn closed-loop control.
      2. ``idm``: visual inverse dynamics ``(obs_before, state_before, obs_after) -> delta_action``.
      3. ``multistep_waypoints``: K=3..4 sequential macro delta-EEF planning from one observation.
      4. ``grounding_2d3d``: calibrated 2D-3D EEF pose grounding (emitted whenever calibrated extrinsics exist).
    """
    chord_tol, max_step = rng.choice([(0.8, 8.0), (1.2, 12.0), (1.5, 15.0)])
    steps = label_robot_episode(ep, chord_tol_cm=chord_tol, max_step_cm=max_step)
    if len(steps) < 3:
        return []

    parts = _parts_for_spec(ep.spec)
    cams_desc = _cameras_dict(ep.spec, rot_z_rad=rot_z_rad, extrinsics_b2c=ep.extrinsics_b2c)
    ep_tag = f"{ep.spec.source}/{ep.spec.tag}/{ep.dataset_dir.name}/ep{ep.episode_index}"
    samples: list[dict[str, Any]] = []

    # 1. Subtask Multi-Turn Control
    windows = _subtask_windows(ep, steps, min_turns=4, max_turns=max_turns)
    if windows:
        rng.shuffle(windows)
        for w_idx, (ws, we, w_inst) in enumerate(windows[: max(1, max_mt_windows)]):
            use_global = (w_inst == ep.global_instruction) or rng.random() < 0.4
            task_inst = ep.global_instruction if use_global else w_inst
            sys_text = build_system_prompt(task_inst, parts, cams_desc)
            use_think = rng.random() < 0.70
            msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
            prev_sub = ""
            for local_turn, (step, act) in enumerate(steps[ws:we]):
                state_r = round_state(ep.quantities[step.frame])
                frames = _frame_refs(ep, step.frame)
                u_content: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            f"Measured state: {json.dumps(state_r, separators=(', ', ': '))}\n"
                            "The current camera frames follow. End your response with one json block."
                        ),
                    }
                ]
                for fr in frames:
                    u_content.append({"type": "text", "text": f"[{fr['camera']}]"})
                    u_content.append(_image_block(fr))
                msgs.append({"role": "user", "content": u_content})

                thought: str | None = None
                if use_think:
                    sub = ep.current_instructions[step.frame]
                    bits: list[str] = []
                    if local_turn == 0 and ep.scene_description:
                        first_sent = ep.scene_description.split(".")[0].strip()
                        if len(first_sent) >= 8:
                            bits.append(first_sent + ".")
                    phase = sub if (sub and sub != prev_sub) else ""
                    if phase:
                        prev_sub = phase
                    bits.append(build_kinematic_short_cot(act, phase_label=phase))
                    thought = " ".join(bits)

                ans = build_assistant_turn_text(act, thought=thought)
                parse_action_json(ans)
                msgs.append({"role": "assistant", "content": ans})

            samples.append(
                {
                    "id": f"{ep_tag}#mt_w{w_idx}_rz{int(round(math.degrees(rot_z_rad)))}",
                    "domain": "robot",
                    "task_type": "rot_multiturn" if abs(rot_z_rad) > 1e-6 else "subtask_multiturn",
                    "source": ep.spec.source,
                    "embodiment_tag": ep.spec.tag,
                    "rot_z_deg": round(math.degrees(rot_z_rad), 1),
                    "turn_n": we - ws,
                    "messages": msgs,
                }
            )

    # 2. Visual Inverse Dynamics Modeling (IDM)
    idm_candidates = [i for i in range(len(steps)) if not is_zero_action(steps[i][1])]
    if idm_candidates:
        n_idm = min(2, len(idm_candidates))
        for k, idx in enumerate(rng.sample(idm_candidates, n_idm)):
            step, act = steps[idx]
            state_r = round_state(ep.quantities[step.frame])
            frames_before = _frame_refs(ep, step.frame)
            frames_after = _frame_refs(ep, step.next_frame)
            cam_str = "; ".join(f"[{c}] {desc}" for c, desc in cams_desc.items())
            idm_sys = (
                "You are analyzing a robot transition. Given the initial robot state and camera frames "
                "BEFORE and AFTER an action, output the exact incremental delta-EEF action in a single ```json ... ``` block.\n"
                f"ENVIRONMENT:\n- Cameras: {cam_str}."
            )
            u_content = [
                {
                    "type": "text",
                    "text": f"Initial state: {json.dumps(state_r, separators=(', ', ': '))}\nCamera frames BEFORE:",
                }
            ]
            for fr in frames_before:
                u_content.append({"type": "text", "text": f"[before:{fr['camera']}]"})
                u_content.append(_image_block(fr))
            u_content.append({"type": "text", "text": "\nCamera frames AFTER:"})
            for fr in frames_after:
                u_content.append({"type": "text", "text": f"[after:{fr['camera']}]"})
                u_content.append(_image_block(fr))
            u_content.append({"type": "text", "text": "\nOutput the exact incremental action JSON."})
            thought = build_kinematic_short_cot(act, phase_label="Visual IDM") if rng.random() < 0.5 else None
            samples.append(
                {
                    "id": f"{ep_tag}#idm{k}_f{step.frame}_rz{int(round(math.degrees(rot_z_rad)))}",
                    "domain": "robot",
                    "task_type": "idm",
                    "source": ep.spec.source,
                    "embodiment_tag": ep.spec.tag,
                    "rot_z_deg": round(math.degrees(rot_z_rad), 1),
                    "turn_n": 1,
                    "messages": [
                        {"role": "system", "content": idm_sys},
                        {"role": "user", "content": u_content},
                        {"role": "assistant", "content": build_assistant_turn_text(act, thought=thought)},
                    ],
                }
            )

    # 3. Multi-Step Waypoint Planning (K = 3..4 contiguous macro steps)
    if len(steps) >= 4:
        k_steps = min(4, len(steps))
        valid_starts = [
            s0
            for s0 in range(len(steps) - k_steps + 1)
            if all(steps[s0 + j + 1][0].frame == steps[s0 + j][0].next_frame for j in range(k_steps - 1))
        ]
        if valid_starts:
            s0 = rng.choice(valid_starts)
            step0 = steps[s0][0]
            state_r = round_state(ep.quantities[step0.frame])
            frames0 = _frame_refs(ep, step0.frame)
            sub_goal = ep.current_instructions[step0.frame] or ep.global_instruction
            cam_str = "; ".join(f"[{c}] {desc}" for c, desc in cams_desc.items())
            wp_sys = (
                f"You are controlling a robot. Plan the next {k_steps} sequential incremental delta-EEF actions "
                "toward the task goal as a JSON list inside a single ```json ... ``` block.\n"
                f"ENVIRONMENT:\n- Cameras: {cam_str}.\n- Task: {sub_goal}"
            )
            u_content = [
                {
                    "type": "text",
                    "text": f"Measured state: {json.dumps(state_r, separators=(', ', ': '))}\nPlan the next {k_steps} actions.",
                }
            ]
            for fr in frames0:
                u_content.append({"type": "text", "text": f"[{fr['camera']}]"})
                u_content.append(_image_block(fr))
            wp_list = [plain_action(act) for _, act in steps[s0 : s0 + k_steps]]
            ans_wp = "<think>\n\n</think>\n```json\n" + json.dumps(wp_list, separators=(", ", ": ")) + "\n```"
            samples.append(
                {
                    "id": f"{ep_tag}#wp_s{s0}_rz{int(round(math.degrees(rot_z_rad)))}",
                    "domain": "robot",
                    "task_type": "multistep_waypoints",
                    "source": ep.spec.source,
                    "embodiment_tag": ep.spec.tag,
                    "rot_z_deg": round(math.degrees(rot_z_rad), 1),
                    "turn_n": 1,
                    "messages": [
                        {"role": "system", "content": wp_sys},
                        {"role": "user", "content": u_content},
                        {"role": "assistant", "content": ans_wp},
                    ],
                }
            )

    # 4. Calibrated 2D-3D Pose Grounding (when calibrated extrinsics + intrinsics are available)
    if ep.spec.has_calibrated_extrinsics and ep.extrinsics_b2c and abs(rot_z_rad) < 1e-6:
        ext_cam = next((c for c in ("ext1", "ext2", "head") if c in ep.extrinsics_b2c and c in ep.intrinsics), None)
        if ext_cam is not None:
            feat_key = dict(ep.spec.cameras)[ext_cam]
            img_w, img_h = ep.img_wh.get(ext_cam, (640, 480))
            ext_m = ep.extrinsics_b2c[ext_cam]
            int_m = ep.intrinsics[ext_cam]
            for idx in rng.sample(range(len(steps)), min(4, len(steps))):
                step, act = steps[idx]
                uv_cur = project_point_norm1000(ep.raw_xyz_m[step.frame, :3], ext_m, int_m, img_w, img_h)
                uv_nxt = project_point_norm1000(ep.raw_xyz_m[step.next_frame, :3], ext_m, int_m, img_w, img_h)
                if uv_cur is None or uv_nxt is None:
                    continue
                state_r = round_state(ep.quantities[step.frame])
                sub_goal = ep.current_instructions[step.frame] or ep.global_instruction
                g_sys = (
                    "You are grounding 3D robot end-effector motion onto camera image coordinates. "
                    "Locate the current and target gripper 2D points (normalized [0, 1000]) and output "
                    "the corresponding 3D incremental action JSON.\n"
                    f"ENVIRONMENT:\n- Camera [{ext_cam}]: {cams_desc[ext_cam]}.\n- Task: {sub_goal}"
                )
                u_content = [
                    {
                        "type": "text",
                        "text": f"Measured state: {json.dumps(state_r, separators=(', ', ': '))}\n[{ext_cam}]",
                    },
                    {
                        "type": "image",
                        "mp4": _video_path(ep, feat_key),
                        "frame_index": int(ep.frame_indices[step.frame]),
                        "src_wh": [int(img_w), int(img_h)],
                    },
                    {"type": "text", "text": "Output JSON with keys current_point_2d, target_point_2d, and action."},
                ]
                out_obj = {
                    "current_point_2d": list(uv_cur),
                    "target_point_2d": list(uv_nxt),
                    "action": plain_action(act),
                }
                ans_g = "<think>\n\n</think>\n```json\n" + json.dumps(out_obj, separators=(", ", ": ")) + "\n```"
                samples.append(
                    {
                        "id": f"{ep_tag}#g2d3d_{ext_cam}_f{step.frame}",
                        "domain": "robot",
                        "task_type": "grounding_2d3d",
                        "source": ep.spec.source,
                        "embodiment_tag": ep.spec.tag,
                        "rot_z_deg": 0.0,
                        "turn_n": 1,
                        "messages": [
                            {"role": "system", "content": g_sys},
                            {"role": "user", "content": u_content},
                            {"role": "assistant", "content": ans_g},
                        ],
                    }
                )
                break

    return samples


def download_robodesk_subset(
    repo_id: str = DEFAULT_ROBODESC_REPO,
    subset_path: str = DEFAULT_ROBOCOIN_SUBSET,
    *,
    num_episodes: int = 5,
    cache_dir: Path | str = Path("/tmp/spar_robodesk_cache"),
    download_videos: bool = True,
) -> Path:
    """Download a lightweight slice (metadata + first ``num_episodes``) from Hugging Face RoboDesk.

    Returns the local dataset directory ``<cache_dir>/<subset_path>`` laid out in standard
    LeRobot v2.1 format (``meta/info.json``, ``data/chunk-000/episode_*.parquet``, ``videos/...``).
    """
    from huggingface_hub import HfApi, hf_hub_download

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    subset_clean = subset_path.strip("/")
    local_ds_dir = cache_root / subset_clean

    # 1. Always fetch meta/info.json
    info_rel = f"{subset_clean}/meta/info.json"
    hf_hub_download(repo_id=repo_id, filename=info_rel, repo_type="dataset", local_dir=str(cache_root))
    info = json.loads((local_ds_dir / "meta" / "info.json").read_text())

    # 2. List parquet episodes in chunk-000 (fast shallow tree lookup)
    api = HfApi()
    data_tree = list(
        api.list_repo_tree(
            repo_id=repo_id,
            path_in_repo=f"{subset_clean}/data/chunk-000",
            repo_type="dataset",
            recursive=False,
        )
    )
    parquet_rels = sorted(item.path for item in data_tree if item.path.endswith(".parquet"))[:num_episodes]
    if not parquet_rels:
        raise FileNotFoundError(f"No parquet episodes found under {repo_id}/{subset_clean}/data/chunk-000")

    spec, _, _ = infer_embodiment_spec(local_ds_dir, info=info)
    for rel in parquet_rels:
        hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", local_dir=str(cache_root))
        if download_videos:
            ep_stem = Path(rel).stem  # e.g., episode_000000
            for _, feat_key in spec.cameras:
                vid_rel = f"{subset_clean}/videos/chunk-000/{feat_key}/{ep_stem}.mp4"
                try:
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=vid_rel,
                        repo_type="dataset",
                        local_dir=str(cache_root),
                    )
                except Exception:
                    pass

    return local_ds_dir
