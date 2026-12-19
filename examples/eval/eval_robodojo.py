#!/usr/bin/env python3
"""Closed-loop dual-arm 14-DoF RoboDojo evaluation client for SPAR.

Connects to an OpenAI-compatible vLLM endpoint (e.g. launched via ``examples/serving/serve_5090d.sh``)
using SPAR's canonical bimanual protocol (``left_arm``, ``right_arm``, ``left_gripper``,
``right_gripper``; 3x RGB cameras ``head``, ``left_wrist``, ``right_wrist``).

Modes:
  - ``--run-mode live``   : Drives an official RoboDojo Isaac Sim environment via
                            ``spar.rl_engine.envs.robodojo.env.RoboDojoEnv`` and
                            ``MotionController`` (cuRobo IK, ``obs["vision"][key]["color"]``,
                            ``controller.state()``, ``obs["instruction"]``; requires
                            ``ROBODOJO_ROOT`` and Isaac Sim Python).
  - ``--run-mode replay`` : Evaluates multi-turn 14-DoF closed-loop inference, strict JSON schema
                            validity, and action latency against a live vLLM endpoint over saved
                            episodes or a built-in synthetic bimanual smoke episode.

Supports both ``EpisodeDataset`` nested JSON configs (e.g., ``all54_set0_432.json`` and
``pickup_align_all.json``) and flat JSON lists of episode specification dicts.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spar.inference.edge_engine import OpenAIVLLMActionClient
from spar.inference.suffix_spec import AnchoredCompactionConfig
from spar.rl_engine.envs.robodojo.env import RoboDojoEnv
from spar.rl_engine.sim.env import EpisodeLost

ROBODOJO_SCHEMA: dict[str, tuple[str, ...]] = dict(RoboDojoEnv.SCHEMA)
ROBODOJO_ENV_PROMPT: str = RoboDojoEnv.ENVIRONMENT_PROMPT
ROBODOJO_CAMERAS: tuple[str, ...] = RoboDojoEnv.CAMERAS


def parse_range_spec(raw: Any) -> list[Any]:
    """Expand an EpisodeDataset field value (list or comma/dash range string like ``"0-28,30-54"``)."""
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, str):
        numbers: list[int] = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                first, last = part.split("-", 1)
                numbers.extend(range(int(first), int(last) + 1))
            else:
                numbers.append(int(part))
        return numbers
    return [raw]


def load_episode_specs(path: str | Path) -> list[dict[str, Any]]:
    """Load RoboDojo episode specs from either an EpisodeDataset dict JSON or a flat JSON list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(item) for item in raw]
    if isinstance(raw, dict) and "env" in raw:
        products = raw["env"] if isinstance(raw["env"], list) else [raw["env"]]
        specs: list[dict[str, Any]] = []
        for product in products:
            keys = list(product.keys())
            values = [parse_range_spec(v) for v in product.values()]
            for combo in itertools.product(*values):
                specs.append(dict(zip(keys, combo)))
        return specs
    raise ValueError(f"Unsupported episodes JSON schema in {path}: expected list or dict with 'env' key.")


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
    replay_turns = args.max_turns if args.max_turns > 0 else 4
    replay_eps = args.num_episodes if args.num_episodes > 0 else 1

    episodes_to_run: list[dict[str, Any]] = []
    if args.episodes_dir and (Path(args.episodes_dir) / "episodes.json").is_file():
        ep_dir = Path(args.episodes_dir)
        meta = json.loads((ep_dir / "episodes.json").read_text(encoding="utf-8"))
        dojo_eps = [e for e in meta if "robodojo" in str(e.get("source", "")).lower()] or meta[:1]
        for idx, ep in enumerate(dojo_eps[:replay_eps]):
            frames_seq = []
            states_seq = []
            for ti in range(1, min(len(ep["messages"]), 1 + 2 * replay_turns), 2):
                u_blks = ep["messages"][ti]["content"]
                text_parts = [b["text"] for b in u_blks if b["type"] == "text"]
                img_paths = [ep_dir / b["image"] for b in u_blks if b["type"] == "image"]
                state_str = text_parts[0].split("\n\n")[0] if text_parts else "{}"
                try:
                    st = json.loads(state_str)
                except Exception:
                    st = _build_synthetic_robodojo_episode(1)["initial_state"]
                frames = [
                    (ROBODOJO_CAMERAS[ci], np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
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
        for i in range(replay_eps):
            syn = _build_synthetic_robodojo_episode(turns=replay_turns)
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
            top_p=args.top_p,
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
        "warm_p50_ms": round(float(np.median(warm_lats)), 2)
        if warm_lats
        else (round(float(np.median(all_lats)), 2) if all_lats else 0.0),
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


def run_live_robodojo_episode(
    env: Any,
    spec: dict[str, Any],
    client_factory: Callable[[str], Any],
    *,
    max_turns: int = 0,
    cameras: tuple[str, ...] = ROBODOJO_CAMERAS,
) -> dict[str, Any]:
    """Run one live RoboDojo episode using ``RoboDojoEnv`` (``open`` / ``step`` / ``close``).

    Args:
      env: Instance of ``spar.rl_engine.envs.robodojo.env.RoboDojoEnv`` (or compatible mock).
      spec: Episode specification dict (``task_name``, ``config_name``, ``layout_set``,
            ``layout_id``, ``random_seed``).
      client_factory: Callable taking the resolved task ``instruction`` and returning a
                      stateful action client implementing ``step(state, frames)``.
      max_turns: Optional macro-turn cap (``0`` = unlimited, governed strictly by simulator
                 ``end_flag`` / ``step_lim`` as in the paper protocol).
      cameras: Ordered camera names matching ``env.CAMERAS`` (``head``, ``left_wrist``,
               ``right_wrist``).
    """
    t0 = time.monotonic()
    latencies: list[float] = []
    parse_errors = 0
    end_reason = "unknown"
    success = False
    completed = True
    instruction = ""

    try:
        try:
            obs = env.open()
        except EpisodeLost as exc:
            return {
                **spec,
                "instruction": "",
                "success": False,
                "completed": False,
                "end_reason": f"unstable_reset:{exc}",
                "num_turns": 0,
                "parse_errors": 0,
                "p50_latency_ms": 0.0,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }

        instruction = str(obs.get("instruction") or spec["task_name"])
        client = client_factory(instruction)

        turn = 0
        while not bool(obs.get("done", False)):
            if max_turns > 0 and turn >= max_turns:
                end_reason = "max_turns"
                break
            images = obs.get("images") or []
            frames = [(cam, img) for cam, img in zip(cameras, images)]
            state = obs["state"]
            try:
                action, _raw, stats = client.step(state, frames)
            except Exception as exc:
                parse_errors += 1
                end_reason = f"client_error:{type(exc).__name__}"
                break
            latencies.append(float(stats.get("latency_ms", 0.0)))
            obs = env.step(action)
            turn += 1

        if end_reason == "unknown":
            end_reason = str(obs.get("env_end_reason") or ("done" if obs.get("done") else "stopped"))
        if end_reason == "unstable":
            completed = False
            success = False
        else:
            rewards = obs.get("rewards") or []
            success = (end_reason == "success") or any(float(r) > 0.5 for r in rewards)
    finally:
        env.close()

    return {
        **spec,
        "instruction": instruction,
        "success": bool(success),
        "completed": bool(completed),
        "end_reason": end_reason,
        "num_turns": len(latencies),
        "parse_errors": parse_errors,
        "p50_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def summarize_live_robodojo(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Compute completed-episode SR, conservative SR, macro-task SR, and active-task count."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_task[str(r["task_name"])].append(r)

    per_task = {}
    nonzero_tasks = 0
    macro_completed_vals: list[float] = []
    macro_conservative_vals: list[float] = []
    for task, rows in sorted(by_task.items()):
        comp = [r for r in rows if r.get("completed", True)]
        succ = sum(1 for r in comp if r.get("success"))
        if succ > 0:
            nonzero_tasks += 1
        sr_comp = 100.0 * succ / max(1, len(comp)) if comp else 0.0
        sr_cons = 100.0 * succ / max(1, len(rows))
        if comp:
            macro_completed_vals.append(sr_comp)
        macro_conservative_vals.append(sr_cons)
        per_task[task] = {
            "success": succ,
            "completed": len(comp),
            "expected": len(rows),
            "sr_completed_pct": round(sr_comp, 2),
            "sr_conservative_pct": round(sr_cons, 2),
        }

    completed_rows = [r for r in results if r.get("completed", True)]
    tot_succ = sum(1 for r in completed_rows if r.get("success"))
    tot_comp = len(completed_rows)
    tot_exp = len(results)
    return {
        "benchmark": "robodojo",
        "run_mode": "live",
        "mode": args.mode,
        "served_name": args.served_name,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_turns": args.max_turns,
        "compact_window": args.compact_window,
        "total_expected": tot_exp,
        "total_completed": tot_comp,
        "unstable_or_missing": tot_exp - tot_comp,
        "coverage_pct": round(100.0 * tot_comp / max(1, tot_exp), 2),
        "total_success": tot_succ,
        "overall_sr_completed_pct": round(100.0 * tot_succ / max(1, tot_comp), 2),
        "overall_sr_conservative_pct": round(100.0 * tot_succ / max(1, tot_exp), 2),
        "macro_task_sr_completed_pct": round(float(np.mean(macro_completed_vals)), 2) if macro_completed_vals else 0.0,
        "macro_task_sr_conservative_pct": round(float(np.mean(macro_conservative_vals)), 2) if macro_conservative_vals else 0.0,
        "nonzero_tasks": nonzero_tasks,
        "total_tasks": len(by_task),
        "per_task": per_task,
        "episodes": results,
    }


def run_live_robodojo(args: argparse.Namespace) -> dict[str, Any]:
    """Run live closed-loop evaluation via ``spar.rl_engine.envs.robodojo.env.RoboDojoEnv``."""
    robodojo_root = args.robodojo_root or os.environ.get("ROBODOJO_ROOT", "")
    if not robodojo_root or not Path(robodojo_root).is_dir():
        raise RuntimeError(
            "Live RoboDojo evaluation requires --robodojo-root / ROBODOJO_ROOT pointing to an official "
            "RoboDojo Isaac Sim checkout (https://arxiv.org/abs/2607.04434). "
            "Use --run-mode replay to validate 14-DoF client inference without Isaac Sim."
        )

    robodojo_path = str(Path(robodojo_root).resolve())
    if robodojo_path not in sys.path:
        sys.path.insert(0, robodojo_path)

    if args.episodes_json and Path(args.episodes_json).is_file():
        specs = load_episode_specs(args.episodes_json)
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
    if args.num_episodes > 0:
        specs = specs[: args.num_episodes]

    compaction = (
        AnchoredCompactionConfig(period_m=args.compact_stride, recent_window_w=args.compact_window)
        if args.compact_window > 0
        else None
    )

    from isaacsim import SimulationApp  # type: ignore[import-not-found]

    app = SimulationApp({"headless": True, "enable_cameras": True})
    RoboDojoEnv.app = app
    results: list[dict[str, Any]] = []
    try:
        for ep_idx, raw_spec in enumerate(specs):
            spec = {
                "task_name": str(raw_spec["task_name"]),
                "config_name": str(raw_spec.get("config_name", args.config_name)),
                "layout_set": int(raw_spec.get("layout_set", args.layout_set)),
                "layout_id": int(raw_spec.get("layout_id", args.layout_id)),
                "random_seed": int(raw_spec.get("random_seed", args.seed)),
            }
            env = RoboDojoEnv(
                task_name=spec["task_name"],
                config_name=spec["config_name"],
                layout_set=spec["layout_set"],
                layout_id=spec["layout_id"],
                random_seed=spec["random_seed"],
                return_images=True,
            )

            def _make_client(instr: str, _ep_idx: int = ep_idx) -> OpenAIVLLMActionClient:
                return OpenAIVLLMActionClient(
                    base_url=args.base_url,
                    model_name=args.served_name,
                    environment_prompt=ROBODOJO_ENV_PROMPT,
                    instruction=instr,
                    schema=ROBODOJO_SCHEMA,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=192 if args.mode == "fast" else 512,
                    enable_thinking=(args.mode == "think"),
                    prefill_json_header=(args.mode == "fast" and args.prefill_json_header),
                    uuid_image_cache=args.uuid_image_cache,
                    compaction=compaction,
                    episode_id=f"dojo_live_{_ep_idx}_{time.time_ns()}",
                )

            rec = run_live_robodojo_episode(
                env,
                spec,
                _make_client,
                max_turns=args.max_turns,
                cameras=ROBODOJO_CAMERAS,
            )
            results.append(rec)
            print(
                f"[RoboDojo] {ep_idx + 1}/{len(specs)} task={spec['task_name']} "
                f"set={spec['layout_set']} layout={spec['layout_id']} "
                f"succ={rec['success']} reason={rec['end_reason']} turns={rec['num_turns']} "
                f"p50={rec['p50_latency_ms']:.1f}ms",
                flush=True,
            )

        summary = summarize_live_robodojo(results, args)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n=== ROBODOJO EVAL SUMMARY (live) ===\n"
            f"  Completed SR   : {summary['overall_sr_completed_pct']:.2f}% "
            f"({summary['total_success']}/{summary['total_completed']}, coverage {summary['coverage_pct']:.2f}%)\n"
            f"  Conservative SR: {summary['overall_sr_conservative_pct']:.2f}% "
            f"({summary['total_success']}/{summary['total_expected']})\n"
            f"  Active Tasks   : {summary['nonzero_tasks']}/{summary['total_tasks']}\n",
            flush=True,
        )
        return summary
    finally:
        RoboDojoEnv.app = None
        app.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Closed-loop dual-arm RoboDojo evaluator for SPAR.")
    p.add_argument("--run-mode", choices=["live", "replay"], default="live")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--served-name", default="spar-9b")
    p.add_argument("--mode", choices=["fast", "think"], default="fast")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="Optional macro-turn cap (0 = unlimited, governed by simulator step_lim in live mode; 4 in replay).",
    )
    p.add_argument(
        "--num-episodes",
        type=int,
        default=0,
        help="Max episodes to evaluate (0 = all episodes in --episodes-json; 1 in synthetic replay).",
    )
    p.add_argument("--episodes-dir", default="", help="Optional saved RoboDojo episodes dir for --run-mode replay.")
    p.add_argument(
        "--episodes-json",
        default="",
        help="Episode config JSON (supports both EpisodeDataset dict format such as all54_set0_432.json / pickup_align_all.json and flat list format).",
    )
    p.add_argument("--robodojo-root", default="", help="Path to official RoboDojo checkout for --run-mode live.")
    p.add_argument("--task-name", default="align_blocks")
    p.add_argument("--config-name", default="arx_x5")
    p.add_argument("--layout-set", type=int, default=0)
    p.add_argument("--layout-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--compact-window",
        type=int,
        default=0,
        help="Anchored vision compaction window W (0 = disabled / full history, matching paper evals; set 6 for 24 GB edge GPUs).",
    )
    p.add_argument("--compact-stride", type=int, default=8)
    p.add_argument("--prefill-json-header", action="store_true", default=True)
    p.add_argument("--no-prefill-json-header", dest="prefill_json_header", action="store_false")
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--out", default="", help="Optional JSON summary output path.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.run_mode == "live":
        run_live_robodojo(args)
    else:
        run_replay_eval(args)


if __name__ == "__main__":
    main()
