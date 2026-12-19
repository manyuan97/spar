#!/usr/bin/env python3
"""Closed-loop RoboTwin 2.0 (aloha-agilex, SAPIEN) evaluator for SPAR dual-arm models.

Evaluates SPAR checkpoints against an OpenAI-compatible vLLM endpoint (e.g. ``serve_5090d.sh``)
under the exact paper protocol:
  - 10 tasks x 10 episodes = 100 episodes on ``demo_clean`` (or optional ``--mode demo_randomized``):
    ``beat_block_hammer, blocks_ranking_rgb, click_bell, pick_diverse_bottles, handover_block,
    move_can_pot, open_laptop, pick_dual_bottles, place_empty_cup, stack_blocks_two``
  - ``start_seed=100000``, ``max_turns=45``, ``temperature=0.2``, ``top_p=0.95``
  - 3x 640x480 RGB views (``head``, ``left_wrist``, ``right_wrist`` via ``Large_D435``)
  - ``mplib_screw`` planner with exact aloha-agilex EEF coordinate transforms matching Co-SFT.

Requires an official RoboTwin 2.0 checkout pointed to by ``--robotwin-root`` / ``ROBOTWIN_ROOT``
(https://github.com/RoboTwin-Platform/RoboTwin).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.inference.edge_engine import OpenAIVLLMActionClient

DEFAULT_PAPER_TASKS: tuple[str, ...] = (
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "click_bell",
    "pick_diverse_bottles",
    "handover_block",
    "move_can_pot",
    "open_laptop",
    "pick_dual_bottles",
    "place_empty_cup",
    "stack_blocks_two",
)

DUAL_ARM_SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}

ROBOTWIN_ENV_PROMPT = """Robot and frame:
- left_arm and right_arm share one frame. The origin is midway between the two arms' bases, at the height they are mounted at; +x points forward, +y to the robot's left, +z up.
- left_arm works on the +y side, right_arm on the -y side.

Gripper orientation:
- Both grippers start pointing forward (roll -1.57, pitch 0, yaw 1.57).
- To grasp from above, first turn the gripper to point down: from the start, a roll change of +1.57 points it straight down.
- Pointing down, yaw turns the gripper about the vertical: at yaw 1.57 its fingers sit on its left and right and pinch along y; at yaw 0 they sit in front and behind and pinch along x.

Cameras:
- head: fixed above the robot, looking forward and down. Up in the image is +x (farther from the robot), left is +y.
- left_wrist, right_wrist: one on each gripper, looking along its fingers, which show at the left and right edges of the image. With the gripper pointing straight down at yaw 1.57, up in the image is +x and left is +y.

Ending:
- The episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.

Answer format:
- Every action lists all four parts with every quantity; write 0 for whatever should not change. For example, this action only lowers the right gripper by 5 and closes it:
```json
{"left_arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "right_arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "left_gripper": {"width": 0}, "right_gripper": {"width": -1}}
```
"""

# Verified aloha-agilex kinematics constants (matched to Stage 2 Co-SFT trajectories)
RT_TOOL_OFFSET_M = np.array([0.155, 0.0, 0.0], dtype=np.float64)
RT_GRIPPER_FRAME = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
RT_OPEN_WIDTH_CM = 9.0
P_BASE_WORLD = np.array([0.0, -0.65, 0.0], dtype=np.float64)
P_MID_FP = np.array([0.2310, -0.00465, 0.7815], dtype=np.float64)


def rpy_to_matrix(rpy: Sequence[float] | np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    sy = float(np.hypot(R[0, 0], R[1, 0]))
    if sy > 1e-6:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = float(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = 0.0
    return roll, pitch, yaw


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def quat_wxyz_to_matrix(q_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


R_BASE_WORLD = rpy_to_matrix([0.0, 0.0, np.pi / 2.0])
P_ORIGIN_WORLD = P_BASE_WORLD + R_BASE_WORLD @ P_MID_FP


def robotwin_ee_pose_to_spar(ee_pose: Sequence[float]) -> dict[str, float]:
    """Map SAPIEN world ``fl_link6`` pose ``[x,y,z,qw,qx,qy,qz]`` to SPAR robot-frame finger-pad state (cm, rad)."""
    p_l6_world = np.asarray(ee_pose[:3], dtype=np.float64)
    r_l6_world = quat_wxyz_to_matrix(ee_pose[3:7])
    p_l6_robot = R_BASE_WORLD.T @ (p_l6_world - P_ORIGIN_WORLD)
    r_l6_robot = R_BASE_WORLD.T @ r_l6_world
    tool_cm = (p_l6_robot + r_l6_robot @ RT_TOOL_OFFSET_M) * 100.0
    r, p, y = matrix_to_rpy(r_l6_robot @ RT_GRIPPER_FRAME)
    return {"x": float(tool_cm[0]), "y": float(tool_cm[1]), "z": float(tool_cm[2]), "roll": r, "pitch": p, "yaw": y}


def spar_arm_to_robotwin_tcp_pose(arm_q: dict[str, float]) -> list[float]:
    """Exact inverse of ``robotwin_ee_pose_to_spar`` returning RoboTwin ``take_action(action_type='ee')`` pose."""
    p_tool_robot = np.array([arm_q["x"], arm_q["y"], arm_q["z"]], dtype=np.float64) / 100.0
    r_grip_robot = rpy_to_matrix([arm_q["roll"], arm_q["pitch"], arm_q["yaw"]])
    r_link6_robot = r_grip_robot @ RT_GRIPPER_FRAME.T
    p_link6_robot = p_tool_robot - r_link6_robot @ RT_TOOL_OFFSET_M
    p_link6_world = P_ORIGIN_WORLD + R_BASE_WORLD @ p_link6_robot
    r_link6_world = R_BASE_WORLD @ r_link6_robot
    q_wxyz = matrix_to_quat_wxyz(r_link6_world)
    return p_link6_world.tolist() + q_wxyz.tolist()


def robotwin_quantities_of_env(env: Any) -> dict[str, dict[str, float]]:
    lj = env.robot.get_left_arm_real_jointState()
    rj = env.robot.get_right_arm_real_jointState()
    return {
        "left_arm": robotwin_ee_pose_to_spar(env.robot.get_left_ee_pose()),
        "left_gripper": {"width": float(RT_OPEN_WIDTH_CM * np.clip(lj[6], 0.0, 1.0))},
        "right_arm": robotwin_ee_pose_to_spar(env.robot.get_right_ee_pose()),
        "right_gripper": {"width": float(RT_OPEN_WIDTH_CM * np.clip(rj[6], 0.0, 1.0))},
    }


def build_task_args(robotwin_root: Path, task_name: str, task_config: str = "demo_clean") -> dict[str, Any]:
    cfg = yaml.safe_load((robotwin_root / "task_config" / f"{task_config}.yml").read_text(encoding="utf-8"))
    cfg["task_name"] = task_name
    cfg["save_data"] = False
    cfg["render_freq"] = 0
    cfg["eval_mode"] = True
    emb_types = yaml.safe_load((robotwin_root / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8"))
    emb = cfg["embodiment"]
    rfile = emb_types[emb[0]]["file_path"]
    cfg["left_robot_file"] = rfile
    cfg["right_robot_file"] = rfile
    cfg["dual_arm_embodied"] = True
    ecfg = yaml.safe_load((robotwin_root / rfile / "config.yml").read_text(encoding="utf-8"))
    ecfg["planner"] = "mplib_screw"
    cfg["left_embodiment_config"] = ecfg
    cfg["right_embodiment_config"] = ecfg
    cfg["embodiment_name"] = emb[0]
    cam_cfg = yaml.safe_load((robotwin_root / "task_config" / "_camera_config.yml").read_text(encoding="utf-8"))
    # Match exact 640x480 training image resolution (Large_D435 has identical fovy=37 to D435)
    if cfg["camera"].get("head_camera_type") == "D435" and "Large_D435" in cam_cfg:
        cfg["camera"]["head_camera_type"] = "Large_D435"
    if cfg["camera"].get("wrist_camera_type") == "D435" and "Large_D435" in cam_cfg:
        cfg["camera"]["wrist_camera_type"] = "Large_D435"
    cfg["head_camera_h"] = cam_cfg[cfg["camera"]["head_camera_type"]]["h"]
    cfg["head_camera_w"] = cam_cfg[cfg["camera"]["head_camera_type"]]["w"]
    cfg["wrist_camera_h"] = cam_cfg[cfg["camera"]["wrist_camera_type"]]["h"]
    cfg["wrist_camera_w"] = cam_cfg[cfg["camera"]["wrist_camera_type"]]["w"]
    cfg["need_plan"] = True
    return cfg


def eval_task(
    robotwin_root: Path,
    task_name: str,
    task_config: str,
    base_url: str,
    served_name: str,
    episodes_per_task: int,
    start_seed: int,
    max_turns: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    out_jsonl: Path,
) -> dict[str, Any]:
    from envs.utils.create_actor import UnStableError  # type: ignore[import-not-found]
    from generate_episode_instructions import generate_episode_descriptions  # type: ignore[import-not-found]

    mod = importlib.import_module(f"envs.{task_name}")
    cls = getattr(mod, task_name)
    args = build_task_args(robotwin_root, task_name, task_config)
    rng = np.random.default_rng(start_seed + abs(hash(task_name)) % 10000)

    seed = start_seed
    completed = 0
    successes = 0

    while completed < episodes_per_task and seed < start_seed + episodes_per_task * 6:
        # 1. Verify valid seed & extract canonical episode instruction via expert play_once
        env_chk = cls()
        chk_args = dict(args)
        chk_args["eval_mode"] = False
        chk_args["camera"] = {**args["camera"], "collect_head_camera": False, "collect_wrist_camera": False}
        try:
            env_chk.setup_demo(now_ep_num=completed, seed=seed, is_test=True, **chk_args)
            ep_info = env_chk.play_once()
            ok_exp = bool(env_chk.plan_success and env_chk.check_success())
            env_chk.close_env()
        except Exception:
            try:
                env_chk.close_env()
            except Exception:
                pass
            seed += 1
            continue
        if not ok_exp:
            seed += 1
            continue

        desc_res = generate_episode_descriptions(task_name, [ep_info["info"]], 1)
        seen_list = desc_res[0].get("seen") or desc_res[0].get("unseen") or [task_name.replace("_", " ")]
        instruction = str(seen_list[int(rng.integers(0, len(seen_list)))])

        # 2. Run closed-loop SPAR rollout on the identical seed
        env = cls()
        t0 = time.monotonic()
        succ = False
        end_reason = "max_turns"
        turns_used = 0
        try:
            env.setup_demo(now_ep_num=completed, seed=seed, is_test=True, **args)
        except UnStableError:
            try:
                env.close_env()
            except Exception:
                pass
            seed += 1
            continue
        try:
            lj0 = env.robot.get_left_arm_real_jointState()
            rj0 = env.robot.get_right_arm_real_jointState()
            lg_cmd, rg_cmd = float(lj0[6]), float(rj0[6])

            client = OpenAIVLLMActionClient(
                base_url=base_url,
                model_name=served_name,
                environment_prompt=ROBOTWIN_ENV_PROMPT,
                instruction=instruction,
                schema=DUAL_ARM_SCHEMA,
                temperature=temperature,
                top_p=top_p,
                max_tokens=192 if not enable_thinking else 512,
                enable_thinking=enable_thinking,
                prefill_json_header=not enable_thinking,
                episode_id=f"rt2_{task_name}_s{seed}_{time.time_ns()}",
            )

            for t in range(max_turns):
                turns_used = t + 1
                obs = env.get_obs()
                live_q = robotwin_quantities_of_env(env)
                cams = [
                    ("head", obs["observation"]["head_camera"]["rgb"]),
                    ("left_wrist", obs["observation"]["left_camera"]["rgb"]),
                    ("right_wrist", obs["observation"]["right_camera"]["rgb"]),
                ]
                try:
                    act, _raw, _stats = client.step(live_q, cams)
                except Exception as exc:
                    end_reason = f"parse_or_llm_err:{type(exc).__name__}"
                    break

                target_q = {
                    arm: {k: live_q[arm][k] + act[arm][k] for k in live_q[arm]}
                    for arm in ("left_arm", "right_arm")
                }
                if abs(act["left_gripper"]["width"]) > 0.3:
                    lg_cmd = 1.0 if act["left_gripper"]["width"] > 0 else 0.0
                if abs(act["right_gripper"]["width"]) > 0.3:
                    rg_cmd = 1.0 if act["right_gripper"]["width"] > 0 else 0.0

                l_idle = all(abs(v) < 1e-4 for v in act["left_arm"].values())
                r_idle = all(abs(v) < 1e-4 for v in act["right_arm"].values())
                l_ee = list(env.robot.get_left_ee_pose()) if l_idle else spar_arm_to_robotwin_tcp_pose(target_q["left_arm"])
                r_ee = list(env.robot.get_right_ee_pose()) if r_idle else spar_arm_to_robotwin_tcp_pose(target_q["right_arm"])
                ee_act = np.array(l_ee + [lg_cmd] + r_ee + [rg_cmd], dtype=np.float64)
                env.take_action(ee_act, action_type="ee")
                if env.check_success():
                    succ = True
                    end_reason = "success"
                    break
        except Exception as exc:
            end_reason = f"sim_err:{type(exc).__name__}"
        finally:
            try:
                env.close_env(clear_cache=((completed + 1) % 5 == 0))
            except Exception:
                pass

        rec = {
            "task": task_name,
            "task_config": task_config,
            "seed": seed,
            "instruction": instruction,
            "success": succ,
            "score": 1.0 if succ else 0.0,
            "turns": turns_used,
            "end_reason": end_reason,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        completed += 1
        successes += int(succ)
        print(
            f"[RoboTwin2:{task_config}] {task_name} ep={completed}/{episodes_per_task} "
            f"seed={seed} succ={succ} turns={turns_used} ({end_reason}) "
            f"running={successes}/{completed} ({100 * successes / completed:.1f}%)",
            flush=True,
        )
        seed += 1

    return {
        "task": task_name,
        "episodes": completed,
        "successes": successes,
        "sr_pct": round(100.0 * successes / max(1, completed), 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Closed-loop RoboTwin 2.0 evaluator for SPAR.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-name", default="spar-9b")
    ap.add_argument("--robotwin-root", default="", help="Path to official RoboTwin 2.0 repo (or set ROBOTWIN_ROOT).")
    ap.add_argument("--tasks", default=",".join(DEFAULT_PAPER_TASKS), help="Comma-separated RoboTwin 2.0 task names.")
    ap.add_argument(
        "--mode",
        "--task-config",
        dest="task_config",
        choices=["demo_clean", "demo_randomized"],
        default="demo_clean",
        help="RoboTwin 2.0 scene preset (paper reports demo_clean; demo_randomized also supported).",
    )
    ap.add_argument("--reasoning-mode", choices=["fast", "think"], default="fast")
    ap.add_argument("--enable-thinking", action="store_true", help="Alias for --reasoning-mode think.")
    ap.add_argument("--episodes-per-task", type=int, default=10)
    ap.add_argument("--start-seed", type=int, default=100000)
    ap.add_argument("--max-turns", type=int, default=45)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out-dir", default="./eval_outputs/robotwin2")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    robotwin_root_str = args.robotwin_root or os.environ.get("ROBOTWIN_ROOT", "")
    if not robotwin_root_str or not Path(robotwin_root_str).is_dir():
        raise RuntimeError(
            "RoboTwin 2.0 evaluation requires --robotwin-root / ROBOTWIN_ROOT pointing to an official "
            "RoboTwin 2.0 checkout (https://github.com/RoboTwin-Platform/RoboTwin)."
        )
    robotwin_root = Path(robotwin_root_str).resolve()
    sys.path.insert(0, str(robotwin_root))
    sys.path.insert(0, str(robotwin_root / "description/utils"))
    os.chdir(robotwin_root)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"eval_robotwin2_{args.task_config}.jsonl"
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    enable_thinking = bool(args.enable_thinking or args.reasoning_mode == "think")

    by_task: dict[str, Any] = {}
    tot_ok, tot_n = 0, 0
    for t in tasks:
        res = eval_task(
            robotwin_root=robotwin_root,
            task_name=t,
            task_config=args.task_config,
            base_url=args.base_url,
            served_name=args.served_name,
            episodes_per_task=args.episodes_per_task,
            start_seed=args.start_seed,
            max_turns=args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            enable_thinking=enable_thinking,
            out_jsonl=out_jsonl,
        )
        by_task[t] = res
        tot_ok += res["successes"]
        tot_n += res["episodes"]

    summary = {
        "benchmark": "robotwin2",
        "task_config": args.task_config,
        "reasoning_mode": "think" if enable_thinking else "fast",
        "served_name": args.served_name,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_turns": args.max_turns,
        "start_seed": args.start_seed,
        "total_episodes": tot_n,
        "total_success": tot_ok,
        "overall_sr_pct": round(100.0 * tot_ok / max(1, tot_n), 2),
        "by_task": by_task,
    }
    (out_dir / f"summary_robotwin2_{args.task_config}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n=== ROBOTWIN 2.0 SUMMARY ({args.task_config}) ===\n"
        f"  Overall SR: {summary['overall_sr_pct']:.2f}% ({tot_ok}/{tot_n})\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
