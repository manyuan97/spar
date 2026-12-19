"""Stage-2 SFT LIBERO 4-stage setpoint segmentation, live MuJoCo closed-loop replay & dual-mode JSONL export.

Implements the SPAR Section 3.2 verified-replay data engine for LIBERO HDF5 demonstrations:
  1. Loads raw LIBERO HDF5 demonstration trajectories (``states``, ``actions``, ``model_file``).
  2. Runs 4-stage geometry-preserving setpoint tokenization (dual-branch SO(3) unwrapping,
     chord/SLERP-bounded segmentation, gripper onset backdating, stationary filtering).
  3. Executes live MuJoCo closed-loop replay via a decoupled OSC MotionController, discarding
     failed replays (with optional contact-normal waypoint recovery on baseline misses).
  4. Marks contact-jammed / stalled recovery turns with ``loss_mask = 0`` while preserving
     their rendered camera frames and measured state in the multi-turn history.
  5. Exports verified episodes into both Think (compact kinematic CoT) and 0-CoT Fast JSONL.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spar.data_engine.conversation import build_kinematic_short_cot
from spar.data_engine.robodesk import (
    MultiArmDemo,
    MultiArmLabelConfig,
    MultiArmSetpointLabeler,
    MultiArmStep,
    POSE_QUANTITIES,
    action_of_step,
    matrix_to_rpy,
    plain_action,
    rotation_angle,
    rpy_to_matrix,
    slerp_matrix,
)
from spar.protocol.prompt import (
    RobotPartSpec,
    build_assistant_turn_text,
    build_system_prompt,
    parse_action_json,
)

CONTROL_HZ = 20.0
FRAME_SIZE = 512
GRIP_SPAN_CM = 8.0
LIBERO_SEED = 7
MAX_STEP_N_BY_SUITE: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
DEFAULT_MAX_STEP_N = 600

LIBERO_PARTS: tuple[RobotPartSpec, ...] = (
    RobotPartSpec("arm", "6-DoF EEF pose [x, y, z (cm), roll, pitch, yaw (rad)] in robot base frame"),
    RobotPartSpec("gripper", "parallel-jaw width in cm (0 closed, 8.0 open)"),
)
LIBERO_CAMERAS: dict[str, str] = {
    "agentview": "a fixed camera; the robot's base is at the top of its image, +x points toward the bottom of the image and +y toward its left.",
    "wrist": "a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points toward the top of its image and +y toward its right.",
}
LIBERO_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)
LIBERO_CAMERA_ORDER: tuple[str, ...] = ("agentview", "wrist")
LIBERO_OBS_KEY_BY_CAMERA: dict[str, str] = {
    "agentview": "agentview_image",
    "wrist": "robot0_eye_in_hand_image",
}
_MIRROR_MAP = {"left": "right", "right": "left"}


def mirror_libero_instruction(instruction: str) -> str:
    """Swap left/right words to align with 180-degree rotated LIBERO camera observations."""
    return re.sub(r"\b(left|right)\b", lambda m: _MIRROR_MAP[m.group(1)], instruction)


def ensure_libero_config(demo_dir: Path | str | None = None) -> Path:
    """Create LIBERO's non-interactive ``config.yaml`` before importing ``libero.libero``.

    Prevents LIBERO's first-run ``input()`` prompt from hanging headless data-engine scripts.
    """
    os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH") or f"/tmp/spar_libero_cfg_{os.getuid()}")
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    cfg_file = cfg_dir / "config.yaml"
    if cfg_file.is_file():
        return cfg_file

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Could not locate 'libero' package. Install LIBERO before running live MuJoCo replay.")
    libero_pkg = Path(list(spec.submodule_search_locations)[0])
    bench_root = libero_pkg / "libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    datasets_path = Path(demo_dir).resolve() if demo_dir is not None else (bench_root.parent / "datasets")
    lines = [
        f"benchmark_root: {bench_root}",
        f"bddl_files: {bench_root / 'bddl_files'}",
        f"init_states: {bench_root / 'init_files'}",
        f"datasets: {datasets_path}",
        f"assets: {bench_root / 'assets'}",
    ]
    cfg_file.write_text("\n".join(lines) + "\n")
    return cfg_file


def resolve_bddl_path(bddl_attr: str | Path) -> Path:
    """Resolve an HDF5 ``bddl_file_name`` attribute against the installed LIBERO BDDL directory."""
    from libero.libero import get_libero_path

    p = Path(bddl_attr)
    if p.is_absolute() and p.is_file():
        return p
    return Path(get_libero_path("bddl_files")) / p.parent.name / p.name


def adapt_recorded_bddl(bddl_path: Path, model_xml: str, temp_dir: Path) -> Path:
    """Align legacy recorded salad-dressing object names with released BDDL definitions."""
    if 'name="salad_dressing_1_main"' in model_xml and 'name="new_salad_dressing_1_main"' not in model_xml:
        text = bddl_path.read_text()
        if "new_salad_dressing_1 - new_salad_dressing" in text:
            adapted = temp_dir / bddl_path.name
            if not adapted.exists():
                adapted.write_text(text.replace("new_salad_dressing", "salad_dressing"))
            return adapted
    return bddl_path


def relocate_model_xml(xml_value: str | bytes) -> str:
    """Relocate absolute MJCF asset/mesh paths inside recorded LIBERO XML to local packages."""
    import robosuite
    from libero.libero import get_libero_path

    root = ET.fromstring(xml_value)
    for node in root.iter():
        original = node.get("file")
        if not original:
            continue
        if "/robosuite/" in original:
            path = Path(robosuite.__file__).parent / original.rsplit("/robosuite/", 1)[1]
        elif "/assets/" in original:
            path = Path(get_libero_path("assets")) / original.rsplit("/assets/", 1)[1]
        else:
            path = Path(original)
        if not path.is_file():
            raise FileNotFoundError(f"Missing recorded MJCF asset {original!r} -> {path}")
        node.set("file", str(path.resolve()))
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------------------
# Closed-loop decoupled OSC MotionController for LIBERO Panda
# ---------------------------------------------------------------------------


class LiberoMotionController:
    """Closed-loop setpoint controller driving LIBERO's 20 Hz OSC Panda arm and parallel-jaw gripper."""

    SCHEMA: dict[str, tuple[str, ...]] = {"arm": POSE_QUANTITIES, "gripper": ("width",)}
    DECIMAL_N = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = GRIP_SPAN_CM
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100

    def __init__(self, scene: Any, observation: Mapping[str, np.ndarray], action: Mapping[str, Mapping[str, float]]) -> None:
        import robosuite.utils.transform_utils as T

        self.scene = scene
        self.gripper = scene.robots[0].gripper
        targets = self.measured_quantities(scene, observation)
        for key, delta in action["arm"].items():
            targets[key] += float(delta)

        base_pos, base_rot = self.robot_base(scene)
        self.pos_target = base_pos + base_rot @ (np.array([targets["x"], targets["y"], targets["z"]]) / 100.0)
        self.quat_target = T.mat2quat(base_rot @ rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]]))

        dw = float(action["gripper"]["width"])
        self.opening_target = float(np.sign(dw)) if dw != 0.0 else None
        self.width_target = None if self.opening_target is None else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0

        self.observation = observation
        self.pos, self.quat, self.gap = self._tool(observation)
        self.vel, self.ang_vel = self._velocity()
        self.least_pos_err = self.least_rot_err = math.inf
        self.stall_step_n = self.slow_stall_step_n = 0
        self.is_stopping = False

    def move(self, budget: int) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
        actions: list[list[float]] = []
        rewards: list[float] = []
        for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
            native = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native)
            actions.append(native.tolist())
            rewards.append(float(reward))
            if done:
                return self.observation, actions, rewards, True, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, outcome
        done = len(actions) >= budget
        return self.observation, actions, rewards, done, "budget" if done else "timeout"

    @classmethod
    def state(cls, scene: Any, observation: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
        vals = cls.measured_quantities(scene, observation)
        return {
            part: {k: round(float(vals[k]), cls.DECIMAL_N[k]) + 0.0 for k in keys}
            for part, keys in cls.SCHEMA.items()
        }

    @classmethod
    def measured_quantities(cls, scene: Any, observation: Mapping[str, np.ndarray]) -> dict[str, float]:
        import robosuite.utils.transform_utils as T

        base_pos, base_rot = cls.robot_base(scene)
        tool_pos, tool_quat, gap = cls._tool(observation)
        pos = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
        vals = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
        vals["width"] = gap * 100.0
        return vals

    @staticmethod
    def robot_base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
        sim = scene.sim
        body_id = sim.model.body_name2id("robot0_base")
        return sim.data.body_xpos[body_id].copy(), sim.data.body_xmat[body_id].reshape(3, 3).copy()

    def _arm_offsets(self) -> np.ndarray:
        rot_err = self._rotation(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
        offsets = np.clip((np.concatenate([self.pos_target - self.pos, rot_err]) - self.LEAD_S * twist) / span, -1.0, 1.0)
        if np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD:
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        qpos = sim.data.qpos[robot._ref_joint_pos_indexes]
        lo, hi = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(np.min(np.minimum(qpos - lo, hi - qpos)))

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets
        lam_full, lam_pos, lam_ori, _ = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lam_pos, lam_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lam_full, block_inertia) * (scale[None, :] / scale[:, None])
        coupling_inv = np.linalg.solve(coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T)
        decoupled = coupling_inv @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (np.eye(6) - coupling_inv) @ (twist / scale)
        correction = np.clip(decoupled - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = float(self.gripper.current_action[0])
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def _step_outcome(self) -> str | None:
        prev_gap = self.gap
        self.pos, self.quat, self.gap = self._tool(self.observation)
        self.vel, self.ang_vel = self._velocity()

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
        is_slow = np.linalg.norm(self.vel) < self.REST_MPS and np.linalg.norm(self.ang_vel) < self.REST_RADPS
        fingers_done = (
            self.width_target is None
            or abs(self.gap - prev_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening_reached = (
            self.opening_target is None
            or abs(float(self.gripper.current_action[0]) - self.opening_target) < self.GRIP_RATE / 2
        )
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None

        if arm_reached or pos_err < self.least_pos_err - self.PROGRESS_M or rot_err < self.least_rot_err - self.PROGRESS_RAD:
            self.least_pos_err = min(self.least_pos_err, pos_err)
            self.least_rot_err = min(self.least_rot_err, rot_err)
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (self.slow_stall_step_n >= self.BLOCKED_STEP_N or self.stall_step_n >= self.STALL_STEP_N):
            self.is_stopping = True
            self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
            if is_at_rest:
                return "stopped"
        return None

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        site = self.scene.robots[0].controller.eef_name
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    @staticmethod
    def _tool(obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            np.array(obs["robot0_eef_pos"], dtype=np.float64),
            np.array(obs["robot0_eef_quat"], dtype=np.float64),
            float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1]),
        )

    @staticmethod
    def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
        import robosuite.utils.transform_utils as T

        q = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
        if q[3] < 0.0:
            q = -q
        return T.quat2axisangle(q)


# ---------------------------------------------------------------------------
# Finger contact-normal refinement & scene management
# ---------------------------------------------------------------------------


class FingerContactTracker:
    """Measure finger-to-object contact normals in the robot base frame."""

    def __init__(self, model: Any, base_rotation: np.ndarray) -> None:
        names = [(model.body_id2name(int(body)) or "").lower() for body in model.geom_bodyid]
        self.finger = ["gripper" in n or "finger" in n for n in names]
        background = ("robot", "gripper", "finger", "table", "floor", "world", "mount", "arena")
        self.obj = [bool(n) and not any(part in n for part in background) for n in names]
        self.to_base = base_rotation.T

    def normal(self, data: Any) -> np.ndarray | None:
        normals = []
        for contact in data.contact[: data.ncon]:
            g1, g2 = contact.geom1, contact.geom2
            if self.finger[g1] and self.obj[g2]:
                normals.append(contact.frame[:3])
            elif self.finger[g2] and self.obj[g1]:
                normals.append(-contact.frame[:3])
        return self.to_base @ np.mean(normals, axis=0) if normals else None


@dataclass
class ContactPlan:
    """Contact-interval boundaries and unit push directions for replay recovery."""

    boundaries: list[int]
    directions: np.ndarray

    @classmethod
    def from_normals(cls, normals: Sequence[np.ndarray | None]) -> ContactPlan:
        indices = np.flatnonzero([n is not None for n in normals])
        boundaries: set[int] = set()
        directions = np.zeros((len(normals), 3), dtype=np.float64)
        if len(indices) > 0:
            for window in np.split(indices, np.flatnonzero(np.diff(indices) > 3) + 1):
                if len(window) < 2:
                    continue
                first, last = int(window[0]), int(window[-1])
                before = max(0, first - 2)
                boundaries.update((before, min(first + 1, last), last, min(last + 2, len(normals) - 1)))
                for f in range(before, last + 1):
                    c = max(first, f)
                    nearby = [n for n in normals[max(first, c - 2) : min(last, c + 2) + 1] if n is not None]
                    if nearby:
                        d = np.mean(nearby, axis=0)
                        norm = float(np.linalg.norm(d))
                        if norm > 0.45:
                            directions[f] = d / norm
        return cls(sorted(boundaries), directions)

    def refine(self, demo: MultiArmDemo, steps: Sequence[MultiArmStep], offset_cm: float) -> list[MultiArmStep]:
        refined: list[MultiArmStep] = []
        for step in steps:
            start = step.frame
            cuts = [f for f in self.boundaries if start < f < step.next_frame]
            for idx, end in enumerate([*cuts, step.next_frame]):
                target = dict(demo.quantities[end]["arm"])
                for axis, shift in zip("xyz", self.directions[end] * offset_cm):
                    target[axis] += float(shift)
                grip = step.gripper_opens["gripper"] if idx == 0 else None
                refined.append(MultiArmStep(start, end, {"arm": target}, {"gripper": grip}))
                start = end
        return refined


def open_control_scene(bddl_file: Path) -> Any:
    """Open a headless non-rendering MuJoCo ControlEnv for fast state & physics replay."""
    from libero.libero.envs.env_wrapper import ControlEnv

    scene = ControlEnv(
        bddl_file_name=str(bddl_file),
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        ignore_done=True,
    )
    scene.reset()
    return scene


def open_render_scene(bddl_file: Path, frame_size: int = FRAME_SIZE) -> Any:
    """Open an OffScreenRenderEnv for rendering verified pre-action camera frames."""
    from libero.libero.envs import OffScreenRenderEnv

    scene = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=frame_size,
        camera_widths=frame_size,
        hard_reset=False,
    )
    scene.seed(LIBERO_SEED)
    scene.reset()
    return scene


def set_scene_state(scene: Any, state: np.ndarray, gripper_open: bool) -> dict[str, np.ndarray]:
    obs = scene.regenerate_obs_from_state(state)
    opening = 1.0 if gripper_open else -1.0
    scene.robots[0].gripper.current_action = np.array([opening, -opening])
    return obs


@dataclass(frozen=True)
class RecordedScene:
    """Recorded initial MuJoCo XML + state snapshot of a LIBERO HDF5 episode."""

    bddl: Path
    xml: str
    state: np.ndarray
    gripper_open: bool

    @contextmanager
    def open(self) -> Iterator[tuple[Any, dict[str, np.ndarray]]]:
        py_rng, np_rng = random.getstate(), np.random.get_state()
        try:
            random.seed(LIBERO_SEED)
            np.random.seed(LIBERO_SEED)
            with closing(open_control_scene(self.bddl)) as scene:
                scene.reset_from_xml_string(self.xml)
                scene.sim.reset()
                yield scene, set_scene_state(scene, self.state, self.gripper_open)
        finally:
            random.setstate(py_rng)
            np.random.set_state(np_rng)


def extract_demo_from_recording(
    scene: Any,
    states: np.ndarray,
    actions: np.ndarray,
) -> tuple[MultiArmDemo, ContactPlan, int | None]:
    """Replay recorded MuJoCo states to extract unrounded EEF quantities, contact normals, and success frame."""
    opens = np.asarray(actions[:, -1] < 0, dtype=bool)
    if len(states) == 0 or len(states) != len(opens):
        raise ValueError("Recorded states and actions must be non-empty and aligned.")
    quantities: list[dict[str, dict[str, float]]] = []
    normals: list[np.ndarray | None] = []
    first_success: int | None = None
    contacts = FingerContactTracker(scene.sim.model, LiberoMotionController.robot_base(scene)[1])
    for idx, (state, is_open) in enumerate(zip(states, opens)):
        obs = set_scene_state(scene, state, bool(is_open))
        vals = LiberoMotionController.measured_quantities(scene, obs)
        quantities.append({part: {k: vals[k] for k in keys} for part, keys in LiberoMotionController.SCHEMA.items()})
        normals.append(contacts.normal(scene.sim.data))
        if first_success is None and scene.check_success():
            first_success = idx
    demo = MultiArmDemo(quantities, {"gripper": opens}, np.arange(len(states), dtype=np.float64) / CONTROL_HZ)
    return demo, ContactPlan.from_normals(normals), first_success


def _chunk_arm_step(measured: Mapping[str, float], step: MultiArmStep, max_step_cm: float = 8.0) -> list[MultiArmStep]:
    target = step.arm_targets["arm"]
    if target is None:
        return [step]
    dist_cm = math.dist([measured[k] for k in "xyz"], [target[k] for k in "xyz"])
    if dist_cm <= max_step_cm + 0.5:
        return [step]
    n = max(2, math.ceil(dist_cm / max_step_cm))
    r0 = rpy_to_matrix([measured[k] for k in ("roll", "pitch", "yaw")])
    r1 = rpy_to_matrix([target[k] for k in ("roll", "pitch", "yaw")])
    chunks: list[MultiArmStep] = []
    for i in range(1, n + 1):
        frac = i / n
        pos = {k: float(measured[k] + frac * (target[k] - measured[k])) for k in "xyz"}
        r, p, y = matrix_to_rpy(slerp_matrix(r0, r1, frac))
        sub_target = {**pos, "roll": float(r), "pitch": float(p), "yaw": float(y)}
        grip = step.gripper_opens if i == n else {"gripper": None}
        chunks.append(MultiArmStep(step.frame, step.next_frame, {"arm": sub_target}, grip))
    return chunks


def _pose_errors(measured: Mapping[str, float], target: Mapping[str, float]) -> tuple[float, float]:
    pos_err = math.dist([measured[k] for k in "xyz"], [target[k] for k in "xyz"])
    rot_err = rotation_angle(
        rpy_to_matrix([measured[k] for k in ("roll", "pitch", "yaw")]),
        rpy_to_matrix([target[k] for k in ("roll", "pitch", "yaw")]),
    )
    return pos_err, rot_err


def execute_closed_loop_replay(
    scene: Any,
    observation: dict[str, np.ndarray],
    steps: Sequence[MultiArmStep],
    max_step_n: int,
    *,
    actions: Sequence[dict[str, dict[str, float]]] | None = None,
    capture: bool = False,
) -> tuple[dict[str, Any], list[tuple[dict[str, dict[str, float]], np.ndarray]]]:
    """Execute tokenized macro-steps in live MuJoCo and flag contact-jammed turns for ``loss_mask = 0``."""
    records: list[dict[str, Any]] = []
    snapshots: list[tuple[dict[str, dict[str, float]], np.ndarray]] = []
    count = 0
    success = False
    grip_widths = {"gripper": GRIP_SPAN_CM}

    for idx, step in enumerate(steps):
        if count >= max_step_n:
            break
        if actions is None:
            measured = LiberoMotionController.measured_quantities(scene, observation)
            sub_steps = _chunk_arm_step(measured, step)
            final_target = step.arm_targets["arm"]
        else:
            sub_steps = [step]
            final_target = None

        stalled_streak = 0
        for sub_step in sub_steps:
            if count >= max_step_n:
                break
            if actions is None:
                measured = LiberoMotionController.measured_quantities(scene, observation)
                eff_step = sub_step
                if final_target is not None:
                    live_chunks = _chunk_arm_step(measured, sub_step)
                    if len(live_chunks) > 1:
                        eff_step = MultiArmStep(
                            sub_step.frame,
                            sub_step.next_frame,
                            live_chunks[0].arm_targets,
                            sub_step.gripper_opens,
                        )
                cur = {"arm": measured, "gripper": {"width": measured["width"]}}
                act = action_of_step(eff_step, cur, grip_widths)
                act = parse_action_json("```json\n" + json.dumps(plain_action(act)) + "\n```")
            else:
                measured = None
                eff_step = sub_step
                act = actions[idx]

            if capture:
                snapshots.append((LiberoMotionController.state(scene, observation), scene.get_sim_state().copy()))

            ctrl = LiberoMotionController(scene, observation, act)
            observation, native, rewards, terminal, outcome = ctrl.move(max_step_n - count)
            count += len(native)

            # SPAR Section 3.2: mark contact-jammed/stalled turns with loss_mask=0 while keeping visual history.
            is_jammed = outcome in ("stopped", "timeout")
            rec: dict[str, Any] = {
                "frame": eff_step.frame,
                "next_frame": eff_step.next_frame,
                "action": act,
                "native_step_n": len(native),
                "outcome": outcome,
                "mask_loss": is_jammed,
            }
            target = eff_step.arm_targets["arm"]
            if target is not None:
                after = LiberoMotionController.measured_quantities(scene, observation)
                rec["position_error_cm"], rec["rotation_error_rad"] = _pose_errors(after, target)
                if actions is None and len(sub_steps) > 1 and measured is not None:
                    prog = math.dist([measured[k] for k in "xyz"], [after[k] for k in "xyz"])
                    stalled_streak = stalled_streak + 1 if (outcome == "stopped" and prog < 0.2) else 0
            records.append(rec)

            if terminal:
                success = outcome == "done" and any(r > 0 for r in rewards)
                break
            if stalled_streak >= 2:
                break
        if success or (records and records[-1]["outcome"] in ("done", "budget")):
            break

    return {"done": success, "native_step_n": count, "steps": records}, snapshots


# ---------------------------------------------------------------------------
# Dual-mode (Think + 0-CoT Fast) JSONL conversation formatter with loss_mask
# ---------------------------------------------------------------------------


def build_dual_mode_jsonl_records(
    episode_id: str,
    instruction: str,
    turn_states: Sequence[Mapping[str, Mapping[str, float]]],
    turn_frames: Sequence[Sequence[tuple[str, str]]],
    step_records: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build paired Think (compact kinematic CoT) and 0-CoT Fast multi-turn JSONL records.

    Every assistant message carries an explicit integer ``loss_mask`` (``1`` for verified progress
    turns, ``0`` for contact-jammed/stalled recovery turns whose visual history is still preserved).
    """
    if not (len(turn_states) == len(turn_frames) == len(step_records)):
        raise ValueError("turn_states, turn_frames, and step_records must have identical lengths.")

    sys_prompt = build_system_prompt(instruction, LIBERO_PARTS, LIBERO_CAMERAS, environment_prompt=LIBERO_ENV_PROMPT)

    def _build_one(mode: str, use_think: bool) -> dict[str, Any]:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt, "loss_mask": 0}]
        image_paths: list[str] = []
        masked_turn_indices: list[int] = []

        for turn_idx, (state, frames, rec) in enumerate(zip(turn_states, turn_frames, step_records)):
            act = rec["action"]
            is_masked = bool(rec.get("mask_loss", False))
            if is_masked:
                masked_turn_indices.append(turn_idx)

            u_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"{json.dumps(plain_action(state), separators=(', ', ': '))}\n\n"
                        "The current camera frames follow. End your response with one json block containing the next action."
                    ),
                }
            ]
            for cam_name, rel_path in frames:
                u_content.append({"type": "text", "text": f"[{cam_name}]"})
                u_content.append({"type": "image", "image": rel_path})
                image_paths.append(rel_path)

            msgs.append({"role": "user", "content": u_content, "loss_mask": 0})
            thought = build_kinematic_short_cot(act) if use_think else None
            ans = build_assistant_turn_text(act, thought=thought)
            parse_action_json(ans)
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": ans,
                "loss_mask": 0 if is_masked else 1,
                "replay_outcome": rec.get("outcome", "reached"),
            }
            if use_think and thought:
                asst_msg["reasoning_content"] = thought
            msgs.append(asst_msg)

        out_meta = dict(meta)
        out_meta["masked_turns"] = masked_turn_indices
        masked_turns = len(masked_turn_indices)
        return {
            "id": f"{episode_id}#{mode}",
            "mode": mode,
            "enable_thinking": use_think,
            "source": "libero",
            "instruction": instruction,
            "turn_n": len(step_records),
            "supervised_turn_n": len(step_records) - masked_turns,
            "masked_turn_n": masked_turns,
            "image_n": len(image_paths),
            "images": image_paths,
            "meta": out_meta,
            "messages": msgs,
        }

    return _build_one("think", True), _build_one("fast", False)


def render_libero_frames(render_scene: Any, sim_state: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Render 180-degree oriented RGB arrays for LIBERO's agentview and wrist cameras."""
    obs = render_scene.regenerate_obs_from_state(sim_state)
    return [
        (cam, np.ascontiguousarray(obs[LIBERO_OBS_KEY_BY_CAMERA[cam]][::-1, ::-1], dtype=np.uint8))
        for cam in LIBERO_CAMERA_ORDER
    ]


def replay_and_export_libero_episode(
    group: Any,
    bddl_path: Path,
    model_xml: str,
    suite: str,
    episode_id: str,
    instruction: str,
    *,
    label_config: MultiArmLabelConfig | None = None,
    offset_cm: float = 0.5,
    render_scene: Any | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 4-stage setpoint tokenization + live MuJoCo closed-loop verification on one LIBERO HDF5 demo."""
    states = group["states"][()]
    actions = group["actions"][()]
    budget = MAX_STEP_N_BY_SUITE.get(suite, DEFAULT_MAX_STEP_N)
    initial = RecordedScene(bddl_path, model_xml, states[0], bool(actions[0, -1] < 0))
    cfg = label_config or MultiArmLabelConfig(chord_tol_cm=0.5, chord_tol_rad=0.10, max_step_cm=8.0, max_step_rad=1.6)
    labeler = MultiArmSetpointLabeler(("arm",), ("gripper",), cfg)

    with initial.open() as (env, _):
        demo, contacts, success_frame = extract_demo_from_recording(env, states, actions)

    raw_steps = labeler.steps(demo)
    if success_frame is not None:
        stop = next((i + 1 for i, st in enumerate(raw_steps) if st.next_frame >= success_frame), len(raw_steps))
        raw_steps = raw_steps[:stop]

    grip_widths = {"gripper": GRIP_SPAN_CM}
    baseline_actions = [
        parse_action_json("```json\n" + json.dumps(plain_action(action_of_step(st, demo.quantities[st.frame], grip_widths))) + "\n```")
        for st in raw_steps
    ]

    with initial.open() as (env, obs):
        selected, snapshots = execute_closed_loop_replay(
            env, obs, raw_steps, budget, actions=baseline_actions, capture=True
        )
    method = "baseline" if selected["done"] else "failed"

    # Contact-normal recovery if baseline replay misses task success
    if not selected["done"]:
        refined_plan = contacts.refine(demo, raw_steps, offset_cm)
        with initial.open() as (env, obs):
            cand, _ = execute_closed_loop_replay(env, obs, refined_plan, budget, actions=None, capture=False)
        if cand["done"]:
            lit_actions = [r["action"] for r in cand["steps"]]
            lit_steps = [MultiArmStep(r["frame"], r["next_frame"], {"arm": None}, {"gripper": None}) for r in cand["steps"]]
            with initial.open() as (env, obs):
                verified, snapshots = execute_closed_loop_replay(
                    env, obs, lit_steps, budget, actions=lit_actions, capture=True
                )
            if verified["done"]:
                selected = verified
                method = "contact_normal_recovery"

    report: dict[str, Any] = {
        "episode_id": episode_id,
        "suite": suite,
        "instruction": instruction,
        "raw_frame_n": int(len(states)),
        "source_success_frame": success_frame,
        "tokenized_step_n": len(raw_steps),
        "replay_success": bool(selected["done"]),
        "replay_method": method,
        "replay_turn_n": len(selected["steps"]),
        "replay_native_step_n": int(selected["native_step_n"]),
        "outcomes": [r["outcome"] for r in selected["steps"]],
        "masked_turn_n": sum(1 for r in selected["steps"] if r["mask_loss"]),
        "think_record": None,
        "fast_record": None,
    }

    if not selected["done"]:
        return report

    turn_states: list[dict[str, dict[str, float]]] = []
    turn_frames: list[list[tuple[str, str]]] = []
    if render_scene is not None and out_dir is not None:
        render_scene.reset_from_xml_string(initial.xml)
        render_scene.sim.reset()
        for t_idx, (state_dict, sim_state) in enumerate(snapshots):
            turn_states.append(state_dict)
            frame_list: list[tuple[str, str]] = []
            for cam_name, rgb in render_libero_frames(render_scene, sim_state):
                rel = f"images/{episode_id}/{t_idx:03d}_{cam_name}.jpg"
                dest = out_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(dest, quality=92)
                frame_list.append((cam_name, rel))
            turn_frames.append(frame_list)
    else:
        for t_idx, (state_dict, _) in enumerate(snapshots):
            turn_states.append(state_dict)
            turn_frames.append([(cam, f"images/{episode_id}/{t_idx:03d}_{cam}.jpg") for cam in LIBERO_CAMERA_ORDER])

    meta = {
        "suite": suite,
        "raw_frame_n": int(len(states)),
        "source_success_frame": success_frame,
        "replay_success": True,
        "replay_method": method,
        "replay_native_step_n": int(selected["native_step_n"]),
        "replay_outcomes": [r["outcome"] for r in selected["steps"]],
    }
    think_rec, fast_rec = build_dual_mode_jsonl_records(
        episode_id, instruction, turn_states, turn_frames, selected["steps"], meta
    )
    report["think_record"] = think_rec
    report["fast_record"] = fast_rec
    return report
