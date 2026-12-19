#!/usr/bin/env python3
"""Closed-loop CALVIN (task_D_D, Franka Panda 6-DoF, 5-task sequential chains) evaluator for SPAR.

Matches SPAR's Stage 2 Co-SFT protocol and CoT-ablation evaluation settings:
  - Split: ``calvin_task_D_D`` on ``--num-sequences 100`` 5-task chains (set ``1000`` for full eval)
  - Prompt: ``CALVIN_ENV_PROMPT`` + ``SINGLE_ARM_SCHEMA`` (``arm`` cm/rad + ``gripper`` width 0..8.0 cm)
  - Views: ``[agentview]`` (``rgb_static``, 200x200) + ``[wrist]`` (``rgb_gripper``, 84x84)
  - Control: geodesic SO(3) + linear TCP interpolation into ``calvin_env`` physics substeps
    (<=1.5 cm / <=0.12 rad per substep), bounded by official ``EP_LEN = 360`` physics steps
    and ``--max-turns 45`` per subtask, ``--temperature 0.2``, ``--top-p 0.95``.

Requires an official CALVIN checkout (https://github.com/mees/calvin) and the ``task_D_D``
validation split + ``eval_sequences.json``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.inference.edge_engine import OpenAIVLLMActionClient

CALVIN_OPEN_WIDTH_CM = 8.0
EP_LEN = 360  # Official CALVIN max physics steps per subtask

CALVIN_ENV_PROMPT = """- Robot and frame: Franka Panda 6-DoF single arm in the tabletop world frame (+x right, +y forward, +z up); gripper width ranges from 0 (closed) to 8.0 cm (open).
- agentview: a fixed third-person camera observing the tabletop workspace and robot arm.
- wrist: a camera mounted on the gripper looking forward along the fingers.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.
"""

SINGLE_ARM_SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}


def rpy_to_matrix(rpy: Any) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = 0.0
    return (roll, pitch, yaw)


def _fnv1_32(s: str) -> int:
    try:
        import pyhash  # type: ignore[import-not-found]

        return int(pyhash.fnv1_32()(s))
    except Exception:
        h = 0x811C9DC5
        for b in s.encode("utf-8"):
            h = ((h * 0x01000193) & 0xFFFFFFFF) ^ b
        return h


@contextlib.contextmanager
def _temp_seed(seed: int):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def get_env_state_for_initial_condition(initial_condition: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic initial robot & scene state matching official ``calvin_agent`` evaluation utils."""
    robot_obs = np.array(
        [
            0.02586889,
            -0.2313129,
            0.5712808,
            3.09045411,
            -0.02908596,
            1.50013585,
            0.07999963,
            -1.21779124,
            1.03987629,
            2.11978254,
            -2.34205014,
            -0.87015899,
            1.64119093,
            0.55344928,
            1.0,
        ],
        dtype=np.float64,
    )
    block_rot_z_range = (math.pi / 2 - math.pi / 8, math.pi / 2 + math.pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    seed = _fnv1_32(str(initial_condition.values()))
    with _temp_seed(seed):
        np.random.shuffle(block_table)
        scene_obs = np.zeros(24, dtype=np.float64)
        if initial_condition["slider"] == "left":
            scene_obs[0] = 0.28
        if initial_condition["drawer"] == "open":
            scene_obs[1] = 0.22
        if initial_condition["lightbulb"] == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = initial_condition["lightbulb"]
        scene_obs[5] = initial_condition["led"]
        if initial_condition["red_block"] == "slider_right":
            scene_obs[6:9] = block_slider_right
        elif initial_condition["red_block"] == "slider_left":
            scene_obs[6:9] = block_slider_left
        else:
            scene_obs[6:9] = block_table[0]
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        if initial_condition["blue_block"] == "slider_right":
            scene_obs[12:15] = block_slider_right
        elif initial_condition["blue_block"] == "slider_left":
            scene_obs[12:15] = block_slider_left
        elif initial_condition["red_block"] == "table":
            scene_obs[12:15] = block_table[1]
        else:
            scene_obs[12:15] = block_table[0]
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        if initial_condition["pink_block"] == "slider_right":
            scene_obs[18:21] = block_slider_right
        elif initial_condition["pink_block"] == "slider_left":
            scene_obs[18:21] = block_slider_left
        else:
            scene_obs[18:21] = block_table[1]
        scene_obs[23] = np.random.uniform(*block_rot_z_range)
    return robot_obs, scene_obs


def _slerp_euler(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    R_rel = R1 @ R0.T
    tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-6:
        R_t = R1 if alpha >= 0.5 else R0
    else:
        axis = np.array(
            [R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]],
            dtype=np.float64,
        ) / (2.0 * math.sin(theta))
        a = alpha * theta
        K = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=np.float64,
        )
        R_t = (np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)) @ R0
    return np.asarray(matrix_to_rpy(R_t), dtype=np.float64)


def obs_to_spar_state(obs: dict[str, Any]) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray, float]:
    """Extract SPAR state dict + raw ``(pos_m, R, width_cm)`` from a CALVIN observation."""
    rob = np.asarray(obs["robot_obs"], dtype=np.float64)
    pos_m = rob[0:3].copy()
    R = rpy_to_matrix(rob[3:6])
    rpy = matrix_to_rpy(R)
    width_cm = float(np.clip(rob[6] * 100.0, 0.0, CALVIN_OPEN_WIDTH_CM))
    state = {
        "arm": {
            "x": float(pos_m[0] * 100.0),
            "y": float(pos_m[1] * 100.0),
            "z": float(pos_m[2] * 100.0),
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
            "yaw": float(rpy[2]),
        },
        "gripper": {"width": width_cm},
    }
    return state, pos_m, R, width_cm


def make_calvin_env(dataset_path: str, calvin_repo: str):
    env_pkg = str(Path(calvin_repo).resolve() / "calvin_env")
    if env_pkg not in sys.path:
        sys.path.insert(0, env_pkg)
    import hydra  # type: ignore[import-not-found]
    from omegaconf import OmegaConf  # type: ignore[import-not-found]

    val_folder = Path(dataset_path) / "validation"
    cfg = OmegaConf.load(val_folder / ".hydra" / "merged_config.yaml")
    if hasattr(cfg.env, "cameras") and "tactile" in cfg.env.cameras:
        cfg.env.cameras = OmegaConf.create({k: v for k, v in cfg.env.cameras.items() if k != "tactile"})
    env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)
    conf_dir = Path(calvin_repo) / "calvin_models" / "conf"
    task_oracle = hydra.utils.instantiate(
        OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    )
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    return env, task_oracle, val_annotations


def rollout_subtask(
    env: Any,
    task_oracle: Any,
    base_url: str,
    served_name: str,
    subtask: str,
    instruction: str,
    max_turns: int,
    max_phys_steps: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool,
    max_pos_step_m: float,
    max_rot_step_rad: float,
    settle_steps: int,
    jpeg_quality: int,
) -> dict[str, Any]:
    obs = env.get_obs()
    start_info = env.get_info()
    client = OpenAIVLLMActionClient(
        base_url=base_url,
        model_name=served_name,
        environment_prompt=CALVIN_ENV_PROMPT,
        instruction=instruction,
        schema=SINGLE_ARM_SCHEMA,
        temperature=temperature,
        top_p=top_p,
        max_tokens=160 if not enable_thinking else 512,
        enable_thinking=enable_thinking,
        prefill_json_header=not enable_thinking,
        jpeg_quality=jpeg_quality,
        episode_id=f"calvin_{subtask}_{time.time_ns()}",
    )

    phys_steps = 0
    turns = 0
    parse_errors = 0
    success = False
    t0 = time.time()

    for _turn in range(max_turns):
        if phys_steps >= max_phys_steps:
            break
        state, cur_pos_m, cur_R, cur_width_cm = obs_to_spar_state(obs)
        rgb_static = np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8)
        rgb_gripper = np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8)
        turns += 1
        try:
            act, _raw, _stats = client.step(
                state=state,
                camera_frames=[("agentview", rgb_static), ("wrist", rgb_gripper)],
            )
        except Exception:
            parse_errors += 1
            if parse_errors >= 5:
                break
            continue

        arm = act["arm"]
        dx_m = float(np.clip(float(arm.get("x", 0.0)), -15.0, 15.0)) / 100.0
        dy_m = float(np.clip(float(arm.get("y", 0.0)), -15.0, 15.0)) / 100.0
        dz_m = float(np.clip(float(arm.get("z", 0.0)), -15.0, 15.0)) / 100.0
        droll = float(np.clip(float(arm.get("roll", 0.0)), -2.0, 2.0))
        dpitch = float(np.clip(float(arm.get("pitch", 0.0)), -2.0, 2.0))
        dyaw = float(np.clip(float(arm.get("yaw", 0.0)), -2.0, 2.0))

        target_pos_m = cur_pos_m + np.array([dx_m, dy_m, dz_m], dtype=np.float64)
        cur_arm = state["arm"]
        target_R = rpy_to_matrix((cur_arm["roll"] + droll, cur_arm["pitch"] + dpitch, cur_arm["yaw"] + dyaw))

        grp = act.get("gripper") or {}
        d_width_cm = float(grp.get("width", 0.0))
        target_width_cm = float(np.clip(cur_width_cm + d_width_cm, 0.0, CALVIN_OPEN_WIDTH_CM))
        if d_width_cm <= -0.8:
            grip_cmd = -1
        elif d_width_cm >= 0.8:
            grip_cmd = 1
        else:
            grip_cmd = 1 if target_width_cm >= 4.0 else -1

        pos_dist = float(np.linalg.norm(target_pos_m - cur_pos_m))
        R_rel = target_R @ cur_R.T
        rot_dist = math.acos(float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
        n_move = max(1, int(math.ceil(pos_dist / max_pos_step_m)), int(math.ceil(rot_dist / max_rot_step_rad)))
        n_hold = settle_steps + (6 if abs(d_width_cm) >= 1.5 else 0)
        n_sub = min(n_move + n_hold, max_phys_steps - phys_steps)

        for k in range(1, n_sub + 1):
            alpha = min(1.0, k / float(n_move))
            sub_pos = cur_pos_m + alpha * (target_pos_m - cur_pos_m)
            sub_orn = _slerp_euler(cur_R, target_R, alpha)
            env.robot.apply_action((sub_pos, sub_orn, int(grip_cmd)))
            for _ in range(env.action_repeat):
                env.p.stepSimulation(physicsClientId=env.cid)
            env.scene.step()
            current_info = env.get_info()
            phys_steps += 1
            if len(task_oracle.get_task_info_for_set(start_info, current_info, {subtask})) > 0:
                success = True
                break
        if success:
            break
        obs = env.get_obs()

    return {
        "subtask": subtask,
        "instruction": instruction,
        "success": success,
        "turns": turns,
        "phys_steps": phys_steps,
        "parse_errors": parse_errors,
        "elapsed_s": round(time.time() - t0, 2),
    }


def summarize_calvin_chains(seq_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute official CALVIN 1..5 chain success rates and average completed chain length."""
    n = max(1, len(seq_results))
    lens = [int(r["chain_len"]) for r in seq_results]
    chain_rates = {str(k): round(100.0 * sum(1 for x in lens if x >= k) / n, 2) for k in range(1, 6)}
    return {
        "benchmark": "calvin_task_D_D",
        "num_sequences": len(seq_results),
        "avg_len": round(float(np.mean(lens)), 4) if lens else 0.0,
        "chain_success_rates_pct": chain_rates,
        "sequences": seq_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Closed-loop CALVIN (task_D_D) evaluator for SPAR.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served-name", "--model-name", dest="served_name", default="spar-9b")
    p.add_argument("--calvin-repo", default="", help="Path to official CALVIN checkout (or set CALVIN_REPO).")
    p.add_argument("--dataset-path", default="", help="Path to CALVIN task_D_D dataset dir (or set CALVIN_DATASET_PATH).")
    p.add_argument("--eval-sequences", default="", help="Path to CALVIN eval_sequences.json (or set CALVIN_EVAL_SEQUENCES).")
    p.add_argument("--mode", choices=["fast", "think"], default="fast")
    p.add_argument("--enable-thinking", action="store_true", help="Alias for --mode think.")
    p.add_argument("--num-sequences", type=int, default=100, help="Number of 5-task chains (paper CoT ablation: 100; full: 1000).")
    p.add_argument("--max-turns", type=int, default=45)
    p.add_argument("--max-phys-steps", type=int, default=EP_LEN)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-pos-step-m", type=float, default=0.015)
    p.add_argument("--max-rot-step-rad", type=float, default=0.12)
    p.add_argument("--settle-steps", type=int, default=3)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--worker-idx", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--output-dir", default="./eval_outputs/calvin_d_d")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    calvin_repo = args.calvin_repo or os.environ.get("CALVIN_REPO", "")
    dataset_path = args.dataset_path or os.environ.get("CALVIN_DATASET_PATH", "")
    eval_sequences = args.eval_sequences or os.environ.get("CALVIN_EVAL_SEQUENCES", "")
    if not calvin_repo or not dataset_path or not eval_sequences:
        raise RuntimeError(
            "CALVIN evaluation requires --calvin-repo (CALVIN_REPO), --dataset-path (CALVIN_DATASET_PATH, "
            "pointing to task_D_D), and --eval-sequences (CALVIN_EVAL_SEQUENCES)."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_file = out_dir / f"worker_{args.worker_idx:02d}_of_{args.num_workers:02d}.json"
    enable_thinking = bool(args.enable_thinking or args.mode == "think")

    all_seqs = json.loads(Path(eval_sequences).read_text(encoding="utf-8"))[: args.num_sequences]
    my_indices = [i for i in range(len(all_seqs)) if i % args.num_workers == args.worker_idx]
    env, task_oracle, val_annotations = make_calvin_env(dataset_path, calvin_repo)

    seq_results: list[dict[str, Any]] = []
    try:
        for seq_idx in my_indices:
            initial_state, eval_sequence = all_seqs[seq_idx]
            robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
            env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

            chain_len = 0
            sub_logs = []
            for subtask in eval_sequence:
                lang = str(val_annotations[subtask][0]).split("\n")[0].replace("\u2019", "'")
                res = rollout_subtask(
                    env=env,
                    task_oracle=task_oracle,
                    base_url=args.base_url,
                    served_name=args.served_name,
                    subtask=subtask,
                    instruction=lang,
                    max_turns=args.max_turns,
                    max_phys_steps=args.max_phys_steps,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    enable_thinking=enable_thinking,
                    max_pos_step_m=args.max_pos_step_m,
                    max_rot_step_rad=args.max_rot_step_rad,
                    settle_steps=args.settle_steps,
                    jpeg_quality=args.jpeg_quality,
                )
                sub_logs.append(res)
                if res["success"]:
                    chain_len += 1
                else:
                    break

            seq_results.append({"seq_idx": seq_idx, "chain_len": chain_len, "subtasks": sub_logs})
            print(f"[CALVIN D->D] seq={seq_idx + 1}/{len(all_seqs)} chain_len={chain_len}/5", flush=True)
    finally:
        if hasattr(env, "close"):
            env.close()

    summary = summarize_calvin_chains(seq_results)
    summary["worker_idx"] = args.worker_idx
    summary["num_workers"] = args.num_workers
    summary["temperature"] = args.temperature
    summary["top_p"] = args.top_p
    summary["max_turns"] = args.max_turns
    summary["max_phys_steps"] = args.max_phys_steps
    shard_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.num_workers == 1:
        (out_dir / "summary_calvin.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== CALVIN (task_D_D) SUMMARY ===\n"
        f"  Avg Chain Length: {summary['avg_len']:.3f} / 5 ({summary['num_sequences']} chains)\n"
        f"  Chain Rates (%) : {json.dumps(summary['chain_success_rates_pct'])}\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
