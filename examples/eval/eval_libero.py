#!/usr/bin/env python3
"""Closed-loop LIBERO / LIBERO-Plus / LIBERO-Pro evaluation client for SPAR.

Supports:
  - ``--backend http``   : Connects to any OpenAI-compatible vLLM endpoint (e.g. ``serve_5090d.sh``)
  - ``--backend inproc`` : Direct in-process ``vllm.LLM`` execution (supports RTX 5090D megakernels)
  - ``--sim-python``     : Optional isolated simulator Python executable (e.g. Python 3.10 LIBERO env
                           while the policy client runs in Python 3.12 vLLM) + optional ``--mesa-dir``
                           for headless CPU Mesa ``llvmpipe`` rendering.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Self-contained LIBERO MotionController (7-DoF Panda OSC setpoint law)
# ---------------------------------------------------------------------------
class LiberoMotionController:
    """Executes one SPAR relative setpoint action on LIBERO's Franka Panda via OSC PD control."""

    SCHEMA: dict[str, tuple[str, ...]] = {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
    }
    DECIMAL_N_BY_QUANTITY = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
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
    GIMBAL_LOCK_TOL = 1e-9

    def __init__(self, scene: Any, observation: dict[str, np.ndarray], action: dict[str, Any]) -> None:
        import robosuite.utils.transform_utils as T

        self.scene = scene
        self.gripper = scene.robots[0].gripper

        targets = self._measured_quantities(scene, observation)
        for quantity, change in action["arm"].items():
            targets[quantity] += float(change)

        base_pos, base_rot = self._base(scene)
        self.pos_target = base_pos + base_rot @ (np.array([targets["x"], targets["y"], targets["z"]]) / 100.0)
        self.quat_target = T.mat2quat(
            base_rot @ self._rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]])
        )

        width_change = float(action["gripper"]["width"])
        self.opening_target = float(np.sign(width_change)) if width_change != 0.0 else None
        self.width_target = (
            None if self.opening_target is None else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0
        )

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
            native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native_action)
            actions.append(native_action.tolist())
            rewards.append(float(reward))
            if done:
                return self.observation, actions, rewards, True, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, outcome
        done = len(actions) >= budget
        return self.observation, actions, rewards, done, "budget" if done else "timeout"

    @classmethod
    def state(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        values = cls._measured_quantities(scene, observation)
        return {
            part: {
                quantity: round(float(values[quantity]), cls.DECIMAL_N_BY_QUANTITY[quantity]) + 0.0
                for quantity in quantities
            }
            for part, quantities in cls.SCHEMA.items()
        }

    def _arm_offsets(self) -> np.ndarray:
        rot_err = self._rotation(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
        offsets = np.clip(
            (np.concatenate([self.pos_target - self.pos, rot_err]) - self.LEAD_S * twist) / span, -1.0, 1.0
        )
        if np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD:
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(np.min(np.minimum(joint_positions - lower_limits, upper_limits - joint_positions)))

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets
        lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lambda_full, block_inertia) * (scale[None, :] / scale[:, None])
        coupling_inverse = np.linalg.solve(coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T)
        decoupled_offsets = coupling_inverse @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (
            np.eye(6) - coupling_inverse
        ) @ (twist / scale)
        correction = np.clip(decoupled_offsets - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = self._opening()
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def _step_outcome(self) -> str | None:
        previous_gap = self.gap
        self.pos, self.quat, self.gap = self._tool(self.observation)
        self.vel, self.ang_vel = self._velocity()

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
        is_slow = np.linalg.norm(self.vel) < self.REST_MPS and np.linalg.norm(self.ang_vel) < self.REST_RADPS

        fingers_done = (
            self.width_target is None
            or abs(self.gap - previous_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening_reached = self.opening_target is None or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None

        if (
            arm_reached
            or pos_err < self.least_pos_err - self.PROGRESS_M
            or rot_err < self.least_rot_err - self.PROGRESS_RAD
        ):
            self.least_pos_err, self.least_rot_err = min(self.least_pos_err, pos_err), min(self.least_rot_err, rot_err)
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (
            self.slow_stall_step_n >= self.BLOCKED_STEP_N or self.stall_step_n >= self.STALL_STEP_N
        ):
            self.is_stopping = True
            self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
            if is_at_rest:
                return "stopped"
        return None

    @classmethod
    def _measured_quantities(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, float]:
        import robosuite.utils.transform_utils as T

        base_pos, base_rot = cls._base(scene)
        tool_pos, tool_quat, gap = cls._tool(observation)
        pos = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = cls._matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
        values = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
        values["width"] = gap * 100.0
        return values

    @staticmethod
    def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
        sim = scene.sim
        body = sim.model.body_name2id("robot0_base")
        return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(3, 3).copy()

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        site = self.scene.robots[0].controller.eef_name
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    def _opening(self) -> float:
        return float(self.gripper.current_action[0])

    @staticmethod
    def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            np.array(observation["robot0_eef_pos"], dtype=np.float64),
            np.array(observation["robot0_eef_quat"], dtype=np.float64),
            float(observation["robot0_gripper_qpos"][0] - observation["robot0_gripper_qpos"][1]),
        )

    @staticmethod
    def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
        import robosuite.utils.transform_utils as T

        quat = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
        if quat[3] < 0.0:
            quat = -quat
        return T.quat2axisangle(quat)

    @staticmethod
    def _rpy_to_matrix(rpy: list[float]) -> np.ndarray:
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def _matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])
        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])


LIBERO_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)

MAX_STEP_N_BY_SUITE: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

MIRRORED_SIDE_BY_SIDE: dict[str, str] = {"left": "right", "right": "left"}
LIBERO_PRO_PERTURBATIONS: tuple[str, ...] = ("none", "lan", "object", "swap", "task")
LIBERO_PRO_OOD_PERTURBATIONS: tuple[str, ...] = ("lan", "object", "swap", "task")
LIBERO_PRO_BDDL_INSTRUCTION_PERTURBATIONS: tuple[str, ...] = ("lan", "task")

LIBERO_PLUS_CATEGORY_BY_BENCHMARK_NAME: dict[str, str] = {
    "Camera Viewpoints": "camera",
    "Robot Initial States": "robot",
    "Language Instructions": "language",
    "Light Conditions": "light",
    "Background Textures": "background",
    "Sensor Noise": "noise",
    "Objects Layout": "layout",
}
LIBERO_PLUS_DEFAULT_VIEW: tuple[int, int, int, int, int] = (0, 0, 100, 0, 0)
LIBERO_PLUS_VIEW_RE = re.compile(r"_view_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_initstate_\d+(?:_noise_(\d+))?$")
LIBERO_PLUS_VARIANT_SUFFIX_RE = re.compile(
    r"(_view_.*|_(table|tb|light|add|language)_\d+|(_moved)?_level\d+_sample\d+)$"
)
LIBERO_PLUS_AXIS_TOLERANCE_DEG = 20.0


def mirror_left_right(instruction: str) -> str:
    """Mirror ``left`` / ``right`` in LIBERO instructions to match the 180-deg rotated camera frames."""
    return re.sub(r"\b(left|right)\b", lambda m: MIRRORED_SIDE_BY_SIDE[m.group(1)], instruction)


def resolve_base_suite(suite_or_benchmark: str) -> tuple[str, str]:
    """Split a LIBERO(-Pro) benchmark name into ``(base_suite, perturbation)``."""
    name = suite_or_benchmark.strip()
    if name in MAX_STEP_N_BY_SUITE:
        return name, "none"
    for pert in LIBERO_PRO_OOD_PERTURBATIONS:
        suffix = f"_{pert}"
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            if base in MAX_STEP_N_BY_SUITE:
                return base, pert
    return name, "none"


def max_steps_for_suite(suite_or_benchmark: str) -> int:
    """Return official LIBERO physics step budget, stripping any LIBERO-Pro perturbation suffix."""
    base_suite, _ = resolve_base_suite(suite_or_benchmark)
    return MAX_STEP_N_BY_SUITE.get(base_suite, 300)


def benchmark_name_for_episode(suite: str, perturbation: str | None = None) -> str:
    """Resolve LIBERO benchmark registry name (e.g., ``libero_10`` + ``lan`` -> ``libero_10_lan``)."""
    base_suite, inferred_pert = resolve_base_suite(suite)
    eff_pert = perturbation if perturbation is not None else inferred_pert
    if not eff_pert or eff_pert == "none":
        return base_suite
    return f"{base_suite}_{eff_pert}"


def format_libero_env_prompt(standard_camera: bool = True) -> str:
    """Return the LIBERO environment prompt, stripping fixed axis cues on rotated camera views (>20 deg)."""
    if standard_camera:
        return LIBERO_ENV_PROMPT
    return re.sub(r"^(- agentview: [^;\n]*);.*$", r"\1.", LIBERO_ENV_PROMPT, flags=re.M)


def extract_libero_plus_instruction(
    task_name: str,
    task_language: str,
    category: str | None = None,
) -> str:
    """Extract clean LIBERO-Plus instruction (keeps rewritten language for ``language``; strips variant suffixes else)."""
    if category == "language":
        return str(task_language)
    base_name = LIBERO_PLUS_VARIANT_SUFFIX_RE.sub("", str(task_name))
    if base_name and base_name[0].isupper() and "SCENE" in base_name:
        base_name = base_name[base_name.find("SCENE") + (8 if "SCENE10" in base_name else 7) :]
    return " ".join(base_name.split("_")).strip()


def extract_libero_pro_instruction(
    perturbation: str,
    bddl_path: str,
    fallback_language: str,
    bddl_reader: Callable[[str], dict[str, Any]] | None = None,
) -> str:
    """Extract true LIBERO-Pro instruction: reads BDDL ``language_instruction`` for ``lan`` / ``task``."""
    if perturbation in LIBERO_PRO_BDDL_INSTRUCTION_PERTURBATIONS:
        reader = bddl_reader
        if reader is None:
            from libero.libero.envs.bddl_utils import get_problem_info

            reader = get_problem_info
        return str(reader(bddl_path)["language_instruction"])
    return str(fallback_language)


def _parse_range_spec(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, str):
        out: list[int] = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(part))
        return out
    return [raw]


def load_libero_episodes_json(path: str | Path) -> list[dict[str, Any]]:
    """Expand an EpisodeDataset JSON (e.g., ``libero_pro_1510.json``, ``libero_plus_strat1400.json``) or flat list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(item) for item in raw]
    if isinstance(raw, dict) and "env" in raw:
        products = raw["env"] if isinstance(raw["env"], list) else [raw["env"]]
        episodes: list[dict[str, Any]] = []
        for prod in products:
            keys = list(prod.keys())
            values = [_parse_range_spec(v) for v in prod.values()]
            for combo in itertools.product(*values):
                ep = dict(zip(keys, combo))
                ep["task_id"] = int(ep["task_id"])
                ep["trial_id"] = int(ep.get("trial_id", 0))
                episodes.append(ep)
        return episodes
    raise ValueError(f"Unsupported episodes JSON in {path}: expected list or dict with 'env' key.")


def load_bad_tasks(path: str | Path | None) -> tuple[set[tuple[Any, ...]], set[tuple[Any, ...]]]:
    """Load LIBERO-Pro or LIBERO-Plus ``bad_tasks.json`` into ``(whole_task_exclusions, trial_exclusions)``."""
    whole_bad: set[tuple[Any, ...]] = set()
    trial_bad: set[tuple[Any, ...]] = set()
    if not path or not Path(path).is_file():
        return whole_bad, trial_bad
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in items:
        suite = str(item["suite"])
        tid = int(item["task_id"])
        pert = item.get("perturbation")
        tr = item.get("trial_id")
        if pert is not None:
            if tr is None:
                whole_bad.add((suite, str(pert), tid))
            else:
                trial_bad.add((suite, str(pert), tid, int(tr)))
        else:
            if tr is None:
                whole_bad.add((suite, tid))
            else:
                trial_bad.add((suite, tid, int(tr)))
    return whole_bad, trial_bad


def filter_bad_episodes(
    episodes: list[dict[str, Any]],
    bad_tasks_json: str | Path | None,
) -> list[dict[str, Any]]:
    """Drop episodes listed in a LIBERO-Pro or LIBERO-Plus ``bad_tasks.json``."""
    whole_bad, trial_bad = load_bad_tasks(bad_tasks_json)
    if not whole_bad and not trial_bad:
        return episodes
    kept: list[dict[str, Any]] = []
    for ep in episodes:
        base_suite, inferred_pert = resolve_base_suite(str(ep["suite"]))
        pert = ep.get("perturbation", inferred_pert if "perturbation" in ep or inferred_pert != "none" else None)
        tid = int(ep["task_id"])
        tr = int(ep.get("trial_id", 0))
        if pert is not None:
            if (base_suite, str(pert), tid) in whole_bad or (base_suite, str(pert), tid, tr) in trial_bad:
                continue
        if (base_suite, tid) in whole_bad or (base_suite, tid, tr) in trial_bad:
            continue
        kept.append(ep)
    return kept


def summarize_libero_results(
    results: list[dict[str, Any]],
    *,
    benchmark_variant: str = "libero",
    backend: str = "http",
    mode: str = "fast",
    served_name: str = "",
    wall_clock_s: float = 0.0,
) -> dict[str, Any]:
    """Aggregate LIBERO / LIBERO-Plus / LIBERO-Pro metrics, including official 4-OOD macro-avg excluding ``none``."""
    by_suite: dict[str, dict[str, Any]] = {}
    grouped_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_pert: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_lats: list[float] = []
    warm_lats: list[float] = []

    for r in results:
        grouped_suite[str(r["suite"])].append(r)
        if r.get("perturbation") is not None:
            grouped_pert[str(r["perturbation"])].append(r)
        if r.get("category") is not None:
            grouped_cat[str(r["category"])].append(r)
        lats = r.get("turn_latencies_ms") or []
        all_lats.extend(lats)
        warm_lats.extend(lats[1:])

    for s, eps in sorted(grouped_suite.items()):
        ns = sum(1 for e in eps if e["success"])
        by_suite[s] = {"success": ns, "total": len(eps), "sr_pct": round(100.0 * ns / max(1, len(eps)), 2)}

    tot_succ = sum(1 for r in results if r["success"])
    summary: dict[str, Any] = {
        "benchmark": benchmark_variant,
        "backend": backend,
        "mode": mode,
        "served_name": served_name,
        "total_episodes": len(results),
        "total_success": tot_succ,
        "overall_sr_pct": round(100.0 * tot_succ / max(1, len(results)), 2),
        "by_suite": by_suite,
        "total_action_turns": len(all_lats),
        "warm_p50_ms": round(float(np.median(warm_lats)), 2)
        if warm_lats
        else (round(float(np.median(all_lats)), 2) if all_lats else 0.0),
        "overall_mean_ms": round(float(np.mean(all_lats)), 2) if all_lats else 0.0,
        "wall_clock_s": round(wall_clock_s, 1),
        "episodes": results,
    }

    if grouped_pert:
        by_pert: dict[str, dict[str, Any]] = {}
        ood_srs: list[float] = []
        ood_succ = 0
        ood_tot = 0
        for p, eps in sorted(grouped_pert.items()):
            ns = sum(1 for e in eps if e["success"])
            sr = 100.0 * ns / max(1, len(eps))
            by_pert[p] = {"success": ns, "total": len(eps), "sr_pct": round(sr, 2)}
            if p != "none":
                ood_srs.append(sr)
                ood_succ += ns
                ood_tot += len(eps)
        summary["by_perturbation"] = by_pert
        if ood_srs:
            summary["ood_4pert_macro_sr_pct"] = round(float(np.mean(ood_srs)), 2)
            summary["ood_4pert_micro_sr_pct"] = round(100.0 * ood_succ / max(1, ood_tot), 2)
            summary["ood_4pert_episodes"] = ood_tot

    if grouped_cat:
        by_cat: dict[str, dict[str, Any]] = {}
        cat_srs: list[float] = []
        for c, eps in sorted(grouped_cat.items()):
            ns = sum(1 for e in eps if e["success"])
            sr = 100.0 * ns / max(1, len(eps))
            by_cat[c] = {"success": ns, "total": len(eps), "sr_pct": round(sr, 2)}
            cat_srs.append(sr)
        summary["by_category"] = by_cat
        summary["macro_category_sr_pct"] = round(float(np.mean(cat_srs)), 2)

    return summary


# ---------------------------------------------------------------------------
# 2. Local / Subprocess Simulator Engine
# ---------------------------------------------------------------------------
class LocalLiberoSim:
    """In-process MuJoCo + LIBERO / LIBERO-Plus / LIBERO-Pro simulator wrapper."""

    MIRRORED_SIDE = MIRRORED_SIDE_BY_SIDE
    OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
    STAB_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    SEED = 7
    PROBE_M = 0.10
    PROBE_EPSILON = 1e-9

    def __init__(self, libero_repo: str = "", camera_size: int = 512, benchmark_variant: str = "libero") -> None:
        self.benchmark_variant = str(benchmark_variant)
        if self.benchmark_variant == "libero_plus":
            # Pre-import Wand before robosuite/cv2 so system/conda glib serves both.
            try:
                import wand.api  # type: ignore[import-not-found]  # noqa: F401
            except ImportError:
                pass

        if libero_repo:
            repo_p = Path(libero_repo).resolve()
            if str(repo_p) not in sys.path:
                sys.path.insert(0, str(repo_p))
            lib_root = repo_p / "libero/libero"
            if lib_root.is_dir() and not os.environ.get("LIBERO_CONFIG_PATH"):
                cfg_dir = Path(tempfile.mkdtemp(prefix="spar_libero_cfg_"))
                (cfg_dir / "config.yaml").write_text(
                    f"benchmark_root: {lib_root}\n"
                    f"bddl_files: {lib_root}/bddl_files\n"
                    f"init_states: {lib_root}/init_files\n"
                    f"datasets: {lib_root}/datasets\n"
                    f"assets: {lib_root}/assets\n",
                    encoding="utf-8",
                )
                os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)

        import mujoco  # noqa: F401
        import robosuite.utils.binding_utils  # noqa: F401
        import libero.libero.benchmark as libero_benchmark
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv

        self._libero_benchmark = libero_benchmark
        self._get_benchmark_dict = get_benchmark_dict
        self._OffScreenRenderEnv = OffScreenRenderEnv
        self.camera_size = int(camera_size)
        self.benchmarks: dict[str, Any] = {}
        self._classification_by_suite: dict[str, list[dict[str, Any]]] | None = None
        self.scene: Any = None
        self.observation: dict[str, Any] | None = None
        self.max_step_n = 300
        self.executed_total = 0
        self._active_suite = ""
        self._active_task_name = ""
        self._active_trial_id = 0
        self._active_noise_id = 0
        self._active_view = LIBERO_PLUS_DEFAULT_VIEW
        self._render_cache: dict[tuple, Any] = {}

    def _noop_render(
        self, width=None, height=None, *, camera_name=None, depth=False, mode="offscreen", device_id=-1, segmentation=False
    ):
        h, w = height or 1, width or 1
        key = (h, w, depth)
        res = self._render_cache.get(key)
        if res is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            res = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = res
        return res

    @contextmanager
    def _no_render(self, sc: Any):
        orig = sc.sim.render
        sc.sim.render = self._noop_render
        try:
            yield
        finally:
            sc.sim.render = orig

    @contextmanager
    def _permissive_load(self):
        import torch

        orig = torch.load

        @functools.wraps(orig)
        def _load(*a, **kw):
            kw.setdefault("weights_only", False)
            return orig(*a, **kw)

        torch.load = _load
        try:
            yield
        finally:
            torch.load = orig

    def _get_classification(self, suite: str) -> list[dict[str, Any]]:
        if self._classification_by_suite is None:
            cls_path = os.path.join(os.path.dirname(self._libero_benchmark.__file__), "task_classification.json")
            with open(cls_path, encoding="utf-8") as fh:
                self._classification_by_suite = json.load(fh)
        return self._classification_by_suite[suite]

    def _interest_center(self) -> np.ndarray:
        env = self.scene.env
        positions = []
        for name in dict.fromkeys(env.obj_of_interest):
            if name in env.obj_body_id:
                positions.append(np.array(env.sim.data.body_xpos[env.obj_body_id[name]]))
            else:
                positions.append(np.array(env.sim.data.site_xpos[env.sim.model.site_name2id(name)]))
        return np.mean(positions, axis=0)

    def _camera_matches_prompt(self) -> bool:
        if self._active_view == LIBERO_PLUS_DEFAULT_VIEW:
            return True
        sim = self.scene.env.sim
        cam = sim.model.camera_name2id("agentview")
        position = np.array(sim.data.cam_xpos[cam])
        rotation = np.array(sim.data.cam_xmat[cam]).reshape(3, 3)
        focal = 0.5 * self.camera_size / np.tan(np.radians(float(sim.model.cam_fovy[cam])) / 2.0)
        center = self._interest_center()
        points = (np.stack([center, center + [self.PROBE_M, 0, 0], center + [0, self.PROBE_M, 0]]) - position) @ rotation
        pixels = focal * points[:, [1, 0]] / points[:, [2]]
        angles = []
        for end, expected in ((pixels[1], [1.0, 0.0]), (pixels[2], [0.0, -1.0])):
            direction = end - pixels[0]
            cosine = float(direction @ np.array(expected) / (np.linalg.norm(direction) + self.PROBE_EPSILON))
            angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
        return max(angles) <= LIBERO_PLUS_AXIS_TOLERANCE_DEG

    def num_tasks(self, suite: str, perturbation: str | None = None) -> int:
        bm_name = benchmark_name_for_episode(suite, perturbation)
        bm = self.benchmarks.get(bm_name)
        if bm is None:
            bm = self.benchmarks[bm_name] = self._get_benchmark_dict()[bm_name]()
        return int(bm.get_num_tasks())

    def open_episode(
        self,
        suite: str,
        task_id: int,
        trial_id: int,
        *,
        perturbation: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

        base_suite, inferred_pert = resolve_base_suite(suite)
        eff_pert = perturbation if perturbation is not None else inferred_pert
        bm_name = benchmark_name_for_episode(base_suite, eff_pert if self.benchmark_variant == "libero_pro" else None)
        bm = self.benchmarks.get(bm_name)
        if bm is None:
            bm = self.benchmarks[bm_name] = self._get_benchmark_dict()[bm_name]()

        task_obj = bm.get_task(task_id)
        bddl_file = bm.get_task_bddl_file_path(task_id)
        with self._permissive_load():
            init_states = bm.get_task_init_states(task_id)
        init_state = init_states[trial_id % len(init_states)]

        self._active_suite = base_suite
        self._active_task_name = str(getattr(task_obj, "name", f"{bm_name}_task_{task_id}"))
        self._active_trial_id = int(trial_id)
        self._active_noise_id = 0
        self._active_view = LIBERO_PLUS_DEFAULT_VIEW
        eff_category = category

        if self.benchmark_variant == "libero_plus":
            if eff_category is None:
                try:
                    info = self._get_classification(base_suite)[task_id]
                    eff_category = LIBERO_PLUS_CATEGORY_BY_BENCHMARK_NAME.get(info.get("category", ""), info.get("category"))
                except Exception:
                    eff_category = None
            m = LIBERO_PLUS_VIEW_RE.search(self._active_task_name)
            if m:
                self._active_view = tuple(int(v) for v in m.groups()[:5])  # type: ignore[assignment]
                self._active_noise_id = int(m.group(6)) if m.group(6) else 0

        self.scene = self._OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self.camera_size,
            camera_widths=self.camera_size,
            hard_reset=False,
        )
        if self.benchmark_variant == "libero_plus":
            # Disable LIBERO-Plus's internal unseeded noise hook; _extract_frames applies deterministic SensorNoise.
            self.scene.noise = 0

        self.scene.seed(self.SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)
        with self._no_render(self.scene):
            for _ in range(9):
                self.scene.step(self.STAB_ACTION)
        self.observation, _, _, _ = self.scene.step(self.STAB_ACTION)
        self.max_step_n = max_steps_for_suite(base_suite)
        self.executed_total = 0

        if self.benchmark_variant == "libero_pro":
            raw_instr = extract_libero_pro_instruction(eff_pert, bddl_file, str(task_obj.language))
            standard_camera = True
        elif self.benchmark_variant == "libero_plus":
            raw_instr = extract_libero_plus_instruction(self._active_task_name, str(task_obj.language), eff_category)
            standard_camera = self._camera_matches_prompt()
        else:
            raw_instr = str(task_obj.language)
            standard_camera = True

        instr = mirror_left_right(raw_instr)
        return {
            "state": LiberoMotionController.state(self.scene, self.observation),
            "frames": self._extract_frames(self.observation, step=0),
            "instruction": instr,
            "standard_camera": standard_camera,
            "env_prompt": format_libero_env_prompt(standard_camera),
            "category": eff_category,
            "perturbation": eff_pert if self.benchmark_variant == "libero_pro" else None,
            "done": False,
            "success": False,
            "executed": 0,
            "outcome": None,
        }

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        rem_budget = self.max_step_n - self.executed_total
        if rem_budget <= 0:
            return {
                "state": LiberoMotionController.state(self.scene, self.observation),
                "frames": None,
                "done": True,
                "success": False,
                "executed": 0,
                "outcome": "budget",
            }
        with self._no_render(self.scene):
            self.observation, actions, rewards, done, outcome = LiberoMotionController(
                self.scene, self.observation, action
            ).move(rem_budget)
        self.executed_total += len(actions)
        if self.executed_total >= self.max_step_n:
            done = True
        success = bool(done) and sum(float(r) for r in rewards) > 0.0
        frames = None
        if not done:
            if len(actions) > 0:
                self.observation = self.scene.env._get_observations(force_update=True)
            frames = self._extract_frames(self.observation, step=self.executed_total)
        else:
            self.scene.close()
            self.scene = None
        return {
            "state": LiberoMotionController.state(self.scene, self.observation) if self.scene is not None else None,
            "frames": frames,
            "done": bool(done),
            "success": bool(success),
            "executed": len(actions),
            "outcome": outcome,
        }

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _extract_frames(self, obs: dict[str, Any], step: int = 0) -> list[tuple[str, np.ndarray]]:
        raw0 = np.ascontiguousarray(obs[self.OBS_KEYS[0]], dtype=np.uint8)
        if self.benchmark_variant == "libero_plus" and self._active_noise_id:
            from spar.rl_engine.envs.libero_plus.noise import SensorNoise

            seed = [
                self.SEED,
                zlib.crc32(f"{self._active_suite}/{self._active_task_name}".encode()),
                self._active_trial_id,
                int(step),
            ]
            raw0 = SensorNoise(self._active_noise_id, raw0, np.random.default_rng(seed)).apply()
        im0 = np.ascontiguousarray(raw0[::-1, ::-1], dtype=np.uint8)
        im1 = np.ascontiguousarray(obs[self.OBS_KEYS[1]][::-1, ::-1], dtype=np.uint8)
        return [("agentview", im0), ("wrist", im1)]


def run_sim_worker(libero_repo: str, shm_dir: Path, camera_size: int, benchmark_variant: str = "libero") -> None:
    """Isolated JSON-RPC simulator worker (for cross-Python LIBERO execution)."""
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "device")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    os.environ.setdefault("XDG_RUNTIME_DIR", tempfile.mkdtemp(prefix="spar_xdg_"))

    sim = LocalLiberoSim(libero_repo=libero_repo, camera_size=camera_size, benchmark_variant=benchmark_variant)
    shm_dir.mkdir(parents=True, exist_ok=True)
    f0 = shm_dir / f"libero_sim_{os.getpid()}_cam0.npy"
    f1 = shm_dir / f"libero_sim_{os.getpid()}_cam1.npy"

    def serialize(resp: dict[str, Any]) -> dict[str, Any]:
        frames = resp.pop("frames", None)
        if frames is not None:
            np.save(f0, frames[0][1])
            np.save(f1, frames[1][1])
            resp["frame_paths"] = [str(f0), str(f1)]
        else:
            resp["frame_paths"] = None
        return resp

    proto_out.write(json.dumps({"ready": True}) + "\n")
    proto_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "quit":
            sim.close()
            break
        elif cmd == "num_tasks":
            proto_out.write(
                json.dumps({"num_tasks": sim.num_tasks(req["suite"], perturbation=req.get("perturbation"))}) + "\n"
            )
            proto_out.flush()
        elif cmd == "open":
            resp = sim.open_episode(
                req["suite"],
                int(req["task_id"]),
                int(req["trial_id"]),
                perturbation=req.get("perturbation"),
                category=req.get("category"),
            )
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()
        elif cmd == "step":
            resp = sim.step(req["action"])
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()


class SubprocessLiberoSim:
    """Client proxy talking to ``--worker-mode sim`` in an isolated Python/Mesa environment."""

    def __init__(
        self,
        sim_python: str,
        libero_repo: str,
        mesa_dir: str,
        shm_dir: Path,
        camera_size: int,
        benchmark_variant: str = "libero",
    ) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        env["CUDA_VISIBLE_DEVICES"] = ""
        if mesa_dir:
            mp = Path(mesa_dir).resolve()
            env["LD_LIBRARY_PATH"] = f"{mp}/lib" + (
                os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
            )
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = f"{mp}/share/glvnd/egl_vendor.d/50_mesa.json"
            env["LIBGL_DRIVERS_PATH"] = f"{mp}/lib/dri"
            env["GALLIUM_DRIVER"] = "llvmpipe"
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            env["LP_NUM_THREADS"] = "4"

        cmd = [
            sim_python,
            str(Path(__file__).resolve()),
            "--worker-mode",
            "sim",
            "--benchmark-variant",
            benchmark_variant,
            "--libero-repo",
            libero_repo,
            "--shm-dir",
            str(shm_dir),
            "--camera-size",
            str(camera_size),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        ready = self.proc.stdout.readline()  # type: ignore[union-attr]
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"LIBERO sim worker failed to initialize: {ready!r}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            raise RuntimeError("LIBERO sim worker terminated unexpectedly")
        return json.loads(out)

    def num_tasks(self, suite: str, perturbation: str | None = None) -> int:
        return int(self._call({"cmd": "num_tasks", "suite": suite, "perturbation": perturbation})["num_tasks"])

    def open_episode(
        self,
        suite: str,
        task_id: int,
        trial_id: int,
        *,
        perturbation: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        resp = self._call(
            {
                "cmd": "open",
                "suite": suite,
                "task_id": task_id,
                "trial_id": trial_id,
                "perturbation": perturbation,
                "category": category,
            }
        )
        return self._hydrate(resp)

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        resp = self._call({"cmd": "step", "action": action})
        return self._hydrate(resp)

    @staticmethod
    def _hydrate(resp: dict[str, Any]) -> dict[str, Any]:
        fpaths = resp.pop("frame_paths", None)
        if fpaths:
            resp["frames"] = [("agentview", np.load(fpaths[0])), ("wrist", np.load(fpaths[1]))]
        else:
            resp["frames"] = None
        return resp

    def close(self) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------
# 3. Closed-Loop Evaluator
# ---------------------------------------------------------------------------
def evaluate_libero(args: argparse.Namespace) -> dict[str, Any]:
    from spar.inference.edge_engine import OpenAIVLLMActionClient, format_robot_system_prompt
    from spar.inference.suffix_spec import AnchoredCompactionConfig

    shm_dir = Path(args.shm_dir)
    if args.sim_python:
        sim: Any = SubprocessLiberoSim(
            args.sim_python,
            args.libero_repo,
            args.mesa_dir,
            shm_dir,
            args.camera_size,
            benchmark_variant=args.benchmark_variant,
        )
    else:
        sim = LocalLiberoSim(
            libero_repo=args.libero_repo,
            camera_size=args.camera_size,
            benchmark_variant=args.benchmark_variant,
        )

    inproc_engine = None
    if args.backend == "inproc":
        from spar.edge_5090d.fast_action_engine import Rtx5090DFastActionEngine

        inproc_engine = Rtx5090DFastActionEngine(
            args.model,
            precision=args.precision,
            speculative_method=args.spec_method,
            speculative_tokens=args.spec_tokens,
            periodic_compact_window=args.compact_window,
            periodic_compact_stride=args.compact_stride,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            tp=args.tp,
        )

    compaction = (
        AnchoredCompactionConfig(period_m=args.compact_stride, recent_window_w=args.compact_window)
        if args.compact_window > 0
        else None
    )

    episodes_json = "" if args.full else args.episodes_json
    if episodes_json and Path(episodes_json).is_file():
        episodes = load_libero_episodes_json(episodes_json)
    else:
        suites = (
            ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
            if args.suites == "all"
            else [s.strip() for s in args.suites.split(",") if s.strip()]
        )
        perts = [p.strip() for p in args.perturbations.split(",") if p.strip()]
        if args.benchmark_variant == "libero_pro" and not perts:
            perts = list(LIBERO_PRO_OOD_PERTURBATIONS)

        episodes = []
        for suite in suites:
            base_suite, inferred_pert = resolve_base_suite(suite)
            suite_perts: list[str | None] = (
                [inferred_pert]
                if inferred_pert != "none"
                else (list(perts) if args.benchmark_variant == "libero_pro" else [None])
            )
            for pert in suite_perts:
                n_tasks = sim.num_tasks(base_suite, perturbation=pert)
                if args.task_ids == "all":
                    tids = list(range(n_tasks))
                else:
                    tids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
                for tid in tids:
                    for tr in range(args.trials_per_task):
                        ep_entry: dict[str, Any] = {"suite": base_suite, "task_id": tid, "trial_id": tr}
                        if pert is not None:
                            ep_entry["perturbation"] = pert
                        episodes.append(ep_entry)

    episodes = filter_bad_episodes(episodes, args.bad_tasks_json)

    results: list[dict[str, Any]] = []
    t_wall0 = time.monotonic()

    try:
        for ep_idx, ep in enumerate(episodes):
            obs = sim.open_episode(
                ep["suite"],
                ep["task_id"],
                ep["trial_id"],
                perturbation=ep.get("perturbation"),
                category=ep.get("category"),
            )
            ep_instruction = str(obs.get("instruction", ""))
            ep_standard_camera = bool(obs.get("standard_camera", True))
            ep_env_prompt = str(obs.get("env_prompt") or LIBERO_ENV_PROMPT)
            ep_category = ep.get("category") or obs.get("category")
            ep_pert = ep.get("perturbation") or obs.get("perturbation")
            ep_tag = f"{ep['suite']}" + (f"_{ep_pert}" if ep_pert else "") + f"_t{ep['task_id']}_tr{ep['trial_id']}_{ep_idx}"

            if args.backend == "http":
                client = OpenAIVLLMActionClient(
                    base_url=args.base_url,
                    model_name=args.served_name,
                    environment_prompt=ep_env_prompt,
                    instruction=ep_instruction,
                    schema=LiberoMotionController.SCHEMA,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=160 if args.mode == "fast" else 512,
                    enable_thinking=(args.mode == "think"),
                    prefill_json_header=(args.mode == "fast" and args.prefill_json_header),
                    uuid_image_cache=args.uuid_image_cache,
                    compaction=compaction,
                    episode_id=ep_tag,
                )
            else:
                assert inproc_engine is not None
                sys_prompt = format_robot_system_prompt(ep_env_prompt, ep_instruction)
                inproc_engine.reset_episode(sys_prompt, schema=LiberoMotionController.SCHEMA, episode_id=ep_tag)

            turn_latencies: list[float] = []
            parse_ok_count = 0
            total_exec = 0
            success = False
            done = False
            end_reason = "max_turns"

            ti = 0
            while True:
                if args.max_turns > 0 and ti >= args.max_turns:
                    end_reason = "max_turns"
                    break
                try:
                    if args.backend == "http":
                        action, _raw, stats = client.step(obs["state"], obs["frames"])
                        turn_latencies.append(float(stats["latency_ms"]))
                    else:
                        assert inproc_engine is not None
                        action, wall_ms = inproc_engine.infer_action(
                            obs["state"], obs["frames"], temperature=args.temperature
                        )
                        turn_latencies.append(float(wall_ms))
                    parse_ok_count += 1
                except Exception as exc:
                    end_reason = f"parse_or_infer_error:{type(exc).__name__}"
                    print(f"[LIBERO] {ep_tag} turn {ti}: {exc}", flush=True)
                    break

                obs = sim.step(action)
                total_exec += int(obs["executed"])
                ti += 1
                if obs["done"]:
                    done = True
                    success = bool(obs["success"])
                    end_reason = "success" if success else str(obs.get("outcome") or "done")
                    break

            rec = {
                **ep,
                "instruction": ep_instruction,
                "standard_camera": ep_standard_camera,
                "success": success,
                "done": done,
                "end_reason": end_reason,
                "num_turns": len(turn_latencies),
                "parse_ok_turns": parse_ok_count,
                "executed_steps": total_exec,
                "mean_latency_ms": round(float(np.mean(turn_latencies)), 2) if turn_latencies else 0.0,
                "p50_latency_ms": round(float(np.median(turn_latencies)), 2) if turn_latencies else 0.0,
                "turn_latencies_ms": [round(x, 2) for x in turn_latencies],
            }
            if ep_category is not None:
                rec["category"] = ep_category
            if ep_pert is not None:
                rec["perturbation"] = ep_pert
            results.append(rec)
            print(
                f"[LIBERO] {ep_idx + 1}/{len(episodes)} {ep_tag} "
                f"success={success} turns={rec['num_turns']} exec_steps={total_exec} "
                f"p50={rec['p50_latency_ms']:.1f}ms reason={end_reason}",
                flush=True,
            )
    finally:
        sim.close()

    summary = summarize_libero_results(
        results,
        benchmark_variant=args.benchmark_variant,
        backend=args.backend,
        mode=args.mode,
        served_name=args.served_name if args.backend == "http" else args.model,
        wall_clock_s=time.monotonic() - t_wall0,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    extra_lines = ""
    if "ood_4pert_macro_sr_pct" in summary:
        extra_lines += (
            f"  4-OOD Macro SR : {summary['ood_4pert_macro_sr_pct']:.2f}% (excl. none; {summary['ood_4pert_episodes']} eps)\n"
            f"  By Perturbation: {json.dumps(summary['by_perturbation'])}\n"
        )
    if "by_category" in summary:
        extra_lines += (
            f"  7-Cat Macro SR : {summary['macro_category_sr_pct']:.2f}%\n"
            f"  By Category    : {json.dumps(summary['by_category'])}\n"
        )

    print(
        f"\n=== {args.benchmark_variant.upper()} CLOSED-LOOP SUMMARY ===\n"
        f"  Overall SR     : {summary['overall_sr_pct']:.2f}% ({summary['total_success']}/{summary['total_episodes']})\n"
        f"{extra_lines}"
        f"  By Suite       : {json.dumps(summary['by_suite'])}\n"
        f"  Warm P50 / Mean: {summary['warm_p50_ms']:.2f} ms / {summary['overall_mean_ms']:.2f} ms "
        f"({summary['total_action_turns']} turns)\n"
        f"  Wall Clock     : {summary['wall_clock_s']:.1f} s\n",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Closed-loop LIBERO / LIBERO-Plus / LIBERO-Pro evaluator for SPAR.")
    p.add_argument("--worker-mode", choices=["eval", "sim"], default="eval")
    p.add_argument("--benchmark-variant", choices=["libero", "libero_plus", "libero_pro"], default="libero")
    p.add_argument("--backend", choices=["http", "inproc"], default="http")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--served-name", default="spar-9b", help="Served model name for --backend http.")
    p.add_argument("--model", default="", help="Model directory for --backend inproc.")
    p.add_argument("--precision", default="mixed_nvfp4_fp8", help="Precision mode for --backend inproc.")
    p.add_argument("--spec-method", default="suffix")
    p.add_argument("--spec-tokens", type=int, default=24)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.88)
    p.add_argument("--max-model-len", type=int, default=65536)
    p.add_argument("--mode", choices=["fast", "think"], default="fast")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10", help="Comma-separated suites or 'all'.")
    p.add_argument("--perturbations", default="", help="Comma-separated LIBERO-Pro perturbations (default: lan,object,swap,task).")
    p.add_argument("--task-ids", default="all", help="Comma-separated task IDs or 'all'.")
    p.add_argument("--trials-per-task", type=int, default=50)
    p.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="Optional macro-turn cap (0 = unlimited, governed strictly by official LIBERO physics step limits).",
    )
    p.add_argument("--camera-size", type=int, default=512)
    p.add_argument("--compact-window", type=int, default=0, help="Anchored vision compaction window W (0=disabled).")
    p.add_argument("--compact-stride", type=int, default=8, help="Anchored vision compaction period M.")
    p.add_argument("--prefill-json-header", action="store_true", default=True)
    p.add_argument("--no-prefill-json-header", dest="prefill_json_header", action="store_false")
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--episodes-json", default="", help="Optional EpisodeDataset JSON (e.g., libero_pro_1510.json, libero_plus_strat1400.json).")
    p.add_argument("--bad-tasks-json", default="", help="Optional bad_tasks.json exclusion list.")
    p.add_argument("--full", action="store_true", help="Ignore --episodes-json and run full suite (still filtering --bad-tasks-json).")
    p.add_argument("--sim-python", default="", help="Optional separate Python binary with LIBERO installed.")
    p.add_argument("--libero-repo", default="", help="Optional path to LIBERO / LIBERO-Plus / LIBERO-Pro checkout.")
    p.add_argument("--mesa-dir", default="", help="Optional Mesa llvmpipe prefix for headless CPU rendering.")
    p.add_argument("--shm-dir", default="/dev/shm/spar_libero_frames")
    p.add_argument("--out", default="", help="Optional JSON summary output path.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_mode == "sim":
        run_sim_worker(args.libero_repo, Path(args.shm_dir), args.camera_size, benchmark_variant=args.benchmark_variant)
    else:
        evaluate_libero(args)


if __name__ == "__main__":
    main()
