#!/usr/bin/env python3
"""Closed-loop dual-arm 14-DoF RoboDojo evaluation client for SPAR.

Connects to an OpenAI-compatible vLLM endpoint (e.g. launched via ``examples/serving/serve_5090d.sh``)
using SPAR's canonical bimanual protocol (``left_arm``, ``right_arm``, ``left_gripper``,
``right_gripper``; 3x RGB cameras ``head``, ``left_wrist``, ``right_wrist``).

Modes:
  - ``--run-mode live``   : Drives an official RoboDojo Isaac Sim environment (requires ``ROBODOJO_ROOT``
                            and Isaac Sim Python; see https://arxiv.org/abs/2607.04434).
  - ``--run-mode replay`` : Evaluates multi-turn 14-DoF closed-loop inference, strict JSON schema validity,
                            and action latency against a live vLLM endpoint over saved episodes or a
                            built-in synthetic bimanual smoke episode.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.inference.edge_engine import OpenAIVLLMActionClient
from spar.inference.suffix_spec import AnchoredCompactionConfig

ROBODOJO_SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}

ROBODOJO_ENV_PROMPT = """\
Robot and frame:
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
- Unless the task is to end up holding something, it is done only once both arms are back near the values they started with.

Answer format:
- Every action lists all four parts with every quantity; write 0 for whatever should not change. For example, this action only lowers the right gripper by 5 and closes it:
```json
{"left_arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "right_arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "left_gripper": {"width": 0}, "right_gripper": {"width": -1}}
```"""


def _build_synthetic_robodojo_episode(turns: int = 4) -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    state = {
        "left_arm": {"x": 22.0, "y": 20.0, "z": 24.0, "roll": -1.57, "pitch": 0.0, "yaw": 1.57},
        "right_arm": {"x": 22.0, "y": -20.0, "z": 24.0, "roll": -1.57, "pitch": 0.0, "yaw": 1.57},
        "left_gripper": {"width": 8.0},
        "right_gripper": {"width": 8.0},
    }
    frames_seq = []
    for ti in range(turns):
        f_head = rng.integers(40, 210, size=(480, 640, 3), dtype=np.uint8)
        f_lw = rng.integers(40, 210, size=(480, 640, 3), dtype=np.uint8)
        f_rw = rng.integers(40, 210, size=(480, 640, 3), dtype=np.uint8)
        f_head[0, 0, 0] = ti & 255
        frames_seq.append([("head", f_head), ("left_wrist", f_lw), ("right_wrist", f_rw)])
    return {
        "task_name": "align_blocks",
        "instruction": "align the colored blocks along the center line",
        "initial_state": state,
        "frames_seq": frames_seq,
    }


def run_replay_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run multi-turn 14-DoF bimanual inference + schema validation against a live vLLM endpoint."""
    compaction = (
        AnchoredCompactionConfig(period_m=args.compact_stride, recent_window_w=args.compact_window)
        if args.compact_window > 0
        else None
    )

    episodes_to_run: list[dict[str, Any]] = []
    if args.episodes_dir and (Path(args.episodes_dir) / "episodes.json").is_file():
        ep_dir = Path(args.episodes_dir)
        meta = json.loads((ep_dir / "episodes.json").read_text(encoding="utf-8"))
        dojo_eps = [e for e in meta if "robodojo" in str(e.get("source", "")).lower()] or meta[:1]
        for idx, ep in enumerate(dojo_eps[: args.num_episodes]):
            frames_seq = []
            states_seq = []
            for ti in range(1, min(len(ep["messages"]), 1 + 2 * args.max_turns), 2):
                u_blks = ep["messages"][ti]["content"]
                text_parts = [b["text"] for b in u_blks if b["type"] == "text"]
                img_paths = [ep_dir / b["image"] for b in u_blks if b["type"] == "image"]
                state_str = text_parts[0].split("\n\n")[0] if text_parts else "{}"
                try:
                    st = json.loads(state_str)
                except Exception:
                    st = _build_synthetic_robodojo_episode(1)["initial_state"]
                cam_names = ("head", "left_wrist", "right_wrist")
                frames = [
                    (cam_names[ci], np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
                    for ci, p in enumerate(img_paths[:3])
                ]
                states_seq.append(st)
                frames_seq.append(frames)
            episodes_to_run.append(
                {
                    "task_name": ep.get("source", f"robodojo_{idx}"),
                    "instruction": ep.get("instruction", "perform the dual-arm manipulation task"),
                    "states_seq": states_seq,
                    "frames_seq": frames_seq,
                }
            )
    else:
        for i in range(args.num_episodes):
            syn = _build_synthetic_robodojo_episode(turns=args.max_turns)
            syn["task_name"] = f"{syn['task_name']}_ep{i}"
            episodes_to_run.append(syn)

    results = []
    t_wall0 = time.monotonic()
    for ep_idx, ep in enumerate(episodes_to_run):
        client = OpenAIVLLMActionClient(
            base_url=args.base_url,
            model_name=args.served_name,
            environment_prompt=ROBODOJO_ENV_PROMPT,
            instruction=ep["instruction"],
            schema=ROBODOJO_SCHEMA,
            temperature=args.temperature,
            max_tokens=192 if args.mode == "fast" else 512,
            enable_thinking=(args.mode == "think"),
            prefill_json_header=(args.mode == "fast" and args.prefill_json_header),
            uuid_image_cache=args.uuid_image_cache,
            compaction=compaction,
            episode_id=f"robodojo_{ep_idx}_{time.time_ns()}",
        )

        cur_state = json.loads(json.dumps(ep.get("initial_state") or ep["states_seq"][0]))
        latencies: list[float] = []
        valid_turns = 0
        actions_out = []

        for ti, frames in enumerate(ep["frames_seq"]):
            if "states_seq" in ep:
                cur_state = ep["states_seq"][ti]
            try:
                action, _raw, stats = client.step(cur_state, frames)
                latencies.append(float(stats["latency_ms"]))
                valid_turns += 1
                actions_out.append(action)
                # Integrate deltas into kinematic state for closed-loop synthetic rollout
                if "states_seq" not in ep:
                    for part, deltas in action.items():
                        for k, dv in deltas.items():
                            cur_state[part][k] = float(cur_state[part][k]) + float(dv)
            except Exception as exc:
                print(f"[RoboDojo] ep {ep_idx} turn {ti} error: {exc}", flush=True)
                break

        total_turns = len(ep["frames_seq"])
        rec = {
            "task_name": ep["task_name"],
            "turns_attempted": total_turns,
            "valid_json_turns": valid_turns,
            "json_valid_pct": round(100.0 * valid_turns / max(1, total_turns), 2),
            "p50_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
            "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "turn_latencies_ms": [round(x, 2) for x in latencies],
        }
        results.append(rec)
        print(
            f"[RoboDojo] ep {ep_idx + 1}/{len(episodes_to_run)} task={ep['task_name']} "
            f"valid={valid_turns}/{total_turns} ({rec['json_valid_pct']:.1f}%) p50={rec['p50_latency_ms']:.1f}ms",
            flush=True,
        )

    all_lats = [x for r in results for x in r["turn_latencies_ms"]]
    warm_lats = [x for r in results for x in r["turn_latencies_ms"][1:]]
    tot_valid = sum(r["valid_json_turns"] for r in results)
    tot_att = sum(r["turns_attempted"] for r in results)
    summary = {
        "benchmark": "robodojo",
        "run_mode": "replay",
        "mode": args.mode,
        "served_name": args.served_name,
        "episodes_evaluated": len(results),
        "total_valid_turns": tot_valid,
        "total_attempted_turns": tot_att,
        "json_valid_pct": round(100.0 * tot_valid / max(1, tot_att), 2),
        "warm_p50_ms": round(float(np.median(warm_lats)), 2) if warm_lats else (round(float(np.median(all_lats)), 2) if all_lats else 0.0),
        "overall_mean_ms": round(float(np.mean(all_lats)), 2) if all_lats else 0.0,
        "wall_clock_s": round(time.monotonic() - t_wall0, 1),
        "episodes": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== ROBODOJO EVAL SUMMARY (replay) ===\n"
        f"  14-DoF JSON Validity: {summary['json_valid_pct']:.2f}% ({tot_valid}/{tot_att})\n"
        f"  Warm P50 / Mean     : {summary['warm_p50_ms']:.2f} ms / {summary['overall_mean_ms']:.2f} ms\n",
        flush=True,
    )
    return summary


def run_live_robodojo(args: argparse.Namespace) -> dict[str, Any]:
    """Run live closed-loop evaluation against an official RoboDojo Isaac Sim environment."""
    robodojo_root = args.robodojo_root or os.environ.get("ROBODOJO_ROOT", "")
    if not robodojo_root or not Path(robodojo_root).is_dir():
        raise RuntimeError(
            "Live RoboDojo evaluation requires --robodojo-root / ROBODOJO_ROOT pointing to an official "
            "RoboDojo Isaac Sim checkout (https://arxiv.org/abs/2607.04434). "
            "Use --run-mode replay to validate 14-DoF client inference without Isaac Sim."
        )

    sys.path.insert(0, str(Path(robodojo_root).resolve()))
    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    app = SimulationApp({"headless": True, "enable_cameras": True})
    try:
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR  # type: ignore[import-not-found]
        from omegaconf import OmegaConf  # type: ignore[import-not-found]
        from src.eval_client import eval_env  # type: ignore[import-not-found]
        from task.RoboDojo import task_registry  # type: ignore[import-not-found]
        from utils.load_file import load_yaml  # type: ignore[import-not-found]
        from utils.pipeline_utils import process_config, process_randomization  # type: ignore[import-not-found]

        eval_env.WsModelClient = lambda **kwargs: types.SimpleNamespace(call=lambda **kwargs: None)

        if args.episodes_json and Path(args.episodes_json).is_file():
            specs = json.loads(Path(args.episodes_json).read_text(encoding="utf-8"))
        else:
            specs = [
                {
                    "task_name": args.task_name,
                    "config_name": args.config_name,
                    "layout_set": args.layout_set,
                    "layout_id": args.layout_id,
                    "random_seed": args.seed,
                }
            ]

        compaction = (
            AnchoredCompactionConfig(period_m=args.compact_stride, recent_window_w=args.compact_window)
            if args.compact_window > 0
            else None
        )

        results = []
        cam_map = [("head", "cam_head"), ("left_wrist", "cam_left_wrist"), ("right_wrist", "cam_right_wrist")]

        for ep_idx, spec in enumerate(specs[: args.num_episodes] if args.num_episodes > 0 else specs):
            eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, spec["config_name"] + ".yml"))
            eval_cfg.update(
                task_name=spec["task_name"],
                num_envs=1,
                device_id=0,
                eval_batch=False,
                policy_name="external",
                seed=int(spec["layout_set"]),
                physx_monitor_enabled=True,
                eval_num=1,
            )
            cfg = {
                name: load_yaml(os.path.join(ENV_CONFIG_PATH, name, eval_cfg["config"][name] + ".yml"))
                for name in ("sim", "scene", "camera", "robot")
            }
            cfg["task_env"] = load_yaml(
                task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), spec["task_name"])
            )
            cfg["eval_cfg"] = eval_cfg
            cfg["deploy_cfg"] = {"policy_name": "external", "port": 0, "host": "127.0.0.1"}
            cfg_oc = OmegaConf.create(cfg)
            cfg_oc.sim.scene.num_envs = 1
            cfg_oc = process_randomization(cfg_oc)
            cfg_oc, _ = process_config(cfg_oc, task_name=spec["task_name"])
            OmegaConf.update(cfg_oc, "camera.default_frequency", cfg_oc.eval_cfg.observation.collect_freq, force_add=True)
            cfg_oc.sim.seed = [int(spec.get("random_seed", 0))]

            env = eval_env.create_eval_env(cfg_oc, app)
            env._stream_vision = lambda env_idx, frame: None
            try:
                env.reset(seed=[int(spec["layout_id"])])
                env.run_reward()
                obs = env.get_obs()
                instr = str(getattr(env, "instruction", spec["task_name"]))
                client = OpenAIVLLMActionClient(
                    base_url=args.base_url,
                    model_name=args.served_name,
                    environment_prompt=ROBODOJO_ENV_PROMPT,
                    instruction=instr,
                    schema=ROBODOJO_SCHEMA,
                    temperature=args.temperature,
                    max_tokens=192 if args.mode == "fast" else 512,
                    enable_thinking=(args.mode == "think"),
                    prefill_json_header=(args.mode == "fast" and args.prefill_json_header),
                    uuid_image_cache=args.uuid_image_cache,
                    compaction=compaction,
                    episode_id=f"dojo_live_{ep_idx}_{time.time_ns()}",
                )

                latencies = []
                for _ti in range(args.max_turns):
                    if bool(env.end_flag[0]):
                        break
                    frames = [(name, np.asarray(obs[key][0], dtype=np.uint8)) for name, key in cam_map if key in obs]
                    state = _extract_robodojo_state(obs)
                    action, _raw, stats = client.step(state, frames)
                    latencies.append(float(stats["latency_ms"]))
                    env.step(_action_dict_to_delta_vector(action))
                    env.run_reward()
                    obs = env.get_obs()

                succ = bool(env.success[0]) and 0 not in getattr(env, "unstable_envs", ())
                results.append(
                    {
                        **spec,
                        "success": succ,
                        "num_turns": len(latencies),
                        "p50_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
                    }
                )
            finally:
                env.close()

        tot_succ = sum(1 for r in results if r["success"])
        summary = {
            "benchmark": "robodojo",
            "run_mode": "live",
            "total_episodes": len(results),
            "total_success": tot_succ,
            "overall_sr_pct": round(100.0 * tot_succ / max(1, len(results)), 2),
            "episodes": results,
        }
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        app.close()


def _extract_robodojo_state(obs: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Extract canonical 14-DoF bimanual state (cm, rad) from a RoboDojo observation dict."""
    lp = np.asarray(obs.get("left_eef_pose", np.zeros((1, 6)))[0], dtype=np.float64)
    rp = np.asarray(obs.get("right_eef_pose", np.zeros((1, 6)))[0], dtype=np.float64)
    lg = float(np.asarray(obs.get("left_gripper_width", [0.0]))[0])
    rg = float(np.asarray(obs.get("right_gripper_width", [0.0]))[0])
    return {
        "left_arm": {"x": lp[0] * 100, "y": lp[1] * 100, "z": lp[2] * 100, "roll": lp[3], "pitch": lp[4], "yaw": lp[5]},
        "right_arm": {"x": rp[0] * 100, "y": rp[1] * 100, "z": rp[2] * 100, "roll": rp[3], "pitch": rp[4], "yaw": rp[5]},
        "left_gripper": {"width": lg * 100},
        "right_gripper": {"width": rg * 100},
    }


def _action_dict_to_delta_vector(action: dict[str, dict[str, float]]) -> np.ndarray:
    """Pack a validated 14-DoF SPAR action dict into a `[1, 14]` delta vector (meters, radians)."""
    la, ra = action["left_arm"], action["right_arm"]
    lg, rg = action["left_gripper"], action["right_gripper"]
    return np.array(
        [[
            la["x"] / 100.0, la["y"] / 100.0, la["z"] / 100.0, la["roll"], la["pitch"], la["yaw"], lg["width"] / 100.0,
            ra["x"] / 100.0, ra["y"] / 100.0, ra["z"] / 100.0, ra["roll"], ra["pitch"], ra["yaw"], rg["width"] / 100.0,
        ]],
        dtype=np.float32,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Closed-loop dual-arm RoboDojo evaluator for SPAR.")
    p.add_argument("--run-mode", choices=["live", "replay"], default="replay")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served-name", default="spar-9b")
    p.add_argument("--mode", choices=["fast", "think"], default="fast")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--num-episodes", type=int, default=1)
    p.add_argument("--episodes-dir", default="", help="Optional saved RoboDojo episodes dir for --run-mode replay.")
    p.add_argument("--episodes-json", default="", help="Optional task/layout JSON list for --run-mode live.")
    p.add_argument("--robodojo-root", default="", help="Path to official RoboDojo checkout for --run-mode live.")
    p.add_argument("--task-name", default="align_blocks")
    p.add_argument("--config-name", default="eval_config")
    p.add_argument("--layout-set", type=int, default=0)
    p.add_argument("--layout-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compact-window", type=int, default=6)
    p.add_argument("--compact-stride", type=int, default=8)
    p.add_argument("--prefill-json-header", action="store_true", default=True)
    p.add_argument("--no-prefill-json-header", dest="prefill_json_header", action="store_false")
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--out", default="", help="Optional JSON summary output path.")
    args = p.parse_args()

    if args.run_mode == "live":
        run_live_robodojo(args)
    else:
        run_replay_eval(args)


if __name__ == "__main__":
    main()
