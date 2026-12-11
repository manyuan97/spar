#!/usr/bin/env python3
"""Stage-1 Embodied Continual Pre-Training (CPT) Data Engine Demo.

Demonstrates the end-to-end SPAR Stage-1 physical + VLM co-training pipeline:
  1. Loads real-robot LeRobot v2.1 episodes from ``MeituanRobotics/RoboDesk`` (``robocoin``
     dual-arm AgileX Cobot Magic + optional calibrated ``droid`` subset for 2D-3D grounding).
  2. Runs 4-stage geometry-preserving setpoint tokenization (SO(3) dual-branch unwrapping,
     chord/SLERP segmentation, Schmitt gripper onset backdating, stationary filtering).
  3. Builds all 4 SPAR CPT robot task families:
       - Subtask Multi-Turn Control (``subtask_multiturn`` / ``rot_multiturn``)
       - Visual Inverse Dynamics Modeling (``idm``)
       - Multi-Step Waypoint Planning (``multistep_waypoints``)
       - Calibrated 2D-3D Pose Grounding (``grounding_2d3d``)
  4. Mixes general VLM pre-training data (``lmms-lab/LLaVA-OneVision-1.5-Mid-Training-85M``,
     via Hugging Face repo ID or local mirror path passed through ``--vlm-source``).
  5. Packs into 16,384-token Best-Fit Decreasing (BFD) Pack-Locality shards with
     step-stratified 35% robot / 65% VLM scheduling and block-diagonal ``cu_seqlens`` metadata.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from spar.data_engine.cpt_packer import (
    DEFAULT_VLM_REPO,
    load_tokenizer,
    load_vlm_samples,
    pack_cpt_shards,
)
from spar.data_engine.robodesk import (
    DEFAULT_DROID_SUBSET,
    DEFAULT_ROBOCOIN_SUBSET,
    DEFAULT_ROBODESC_REPO,
    build_cpt_samples_from_episode,
    download_robodesk_subset,
    infer_embodiment_spec,
    load_lerobot_episode,
)


def _strip_binary_fields(sample: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy of a sample with raw image bytes replaced by byte lengths."""
    clean_msgs: list[dict[str, Any]] = []
    for m in sample["messages"]:
        content = m["content"]
        if isinstance(content, list):
            new_blocks = []
            for blk in content:
                if blk.get("type") == "image" and "image_bytes" in blk:
                    nb = {k: v for k, v in blk.items() if k != "image_bytes"}
                    nb["image_bytes_len"] = len(blk["image_bytes"])
                    new_blocks.append(nb)
                else:
                    new_blocks.append(blk)
            clean_msgs.append({**m, "content": new_blocks})
        else:
            clean_msgs.append(m)
    return {**sample, "messages": clean_msgs}


def _collect_robot_samples_from_dir(
    dataset_dir: Path,
    *,
    source_name: str,
    max_episodes: int,
    rng: random.Random,
    add_yaw_aug: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    import pyarrow.parquet as pq

    parquets = sorted(dataset_dir.glob("data/chunk-*/episode_*.parquet"))[:max_episodes]
    if not parquets:
        raise FileNotFoundError(f"No episode parquets found under {dataset_dir}/data/chunk-*/")

    first_cols = pq.read_schema(parquets[0]).names
    spec, fps, img_wh = infer_embodiment_spec(dataset_dir, parquet_columns=first_cols, source=source_name)
    samples: list[dict[str, Any]] = []
    loaded_n = 0

    for idx, pq_path in enumerate(parquets):
        ep = load_lerobot_episode(dataset_dir, pq_path, spec, fps, img_wh=img_wh)
        if ep is None:
            continue
        loaded_n += 1
        samples.extend(build_cpt_samples_from_episode(ep, rng=rng, rot_z_rad=0.0, max_mt_windows=2))

        # Apply base-frame Z-axis rotation augmentation on one episode to demonstrate rot_multiturn
        if add_yaw_aug and idx == 0:
            rot_rad = math.radians(rng.choice([-45.0, 45.0, 90.0]))
            ep_rot = load_lerobot_episode(dataset_dir, pq_path, spec, fps, rot_z_rad=rot_rad, img_wh=img_wh)
            if ep_rot is not None:
                rot_samples = build_cpt_samples_from_episode(ep_rot, rng=rng, rot_z_rad=rot_rad, max_mt_windows=1)
                samples.extend([s for s in rot_samples if s["task_type"] == "rot_multiturn"])

    return samples, loaded_n


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    robot_samples: list[dict[str, Any]] = []
    loaded_episodes = 0

    if args.robot_dir is not None:
        ds_dir = Path(args.robot_dir)
        s_list, n_ep = _collect_robot_samples_from_dir(
            ds_dir, source_name="robodesk_local", max_episodes=args.num_episodes, rng=rng
        )
        robot_samples.extend(s_list)
        loaded_episodes += n_ep
    else:
        print(f"[1/4] Fetching {args.num_episodes} episodes from {args.repo_id}/{args.subset} ...")
        rc_dir = download_robodesk_subset(
            repo_id=args.repo_id,
            subset_path=args.subset,
            num_episodes=args.num_episodes,
            cache_dir=args.cache_dir,
            download_videos=args.download_videos,
        )
        s_list, n_ep = _collect_robot_samples_from_dir(
            rc_dir, source_name="robodesk_robocoin", max_episodes=args.num_episodes, rng=rng
        )
        robot_samples.extend(s_list)
        loaded_episodes += n_ep

        if args.droid_subset and args.droid_episodes > 0:
            print(
                f"[1/4] Fetching {args.droid_episodes} calibrated episodes from "
                f"{args.repo_id}/{args.droid_subset} for 2D-3D pose grounding ..."
            )
            dr_dir = download_robodesk_subset(
                repo_id=args.repo_id,
                subset_path=args.droid_subset,
                num_episodes=args.droid_episodes,
                cache_dir=args.cache_dir,
                download_videos=args.download_videos,
            )
            dr_list, dr_ep = _collect_robot_samples_from_dir(
                dr_dir,
                source_name="robodesk_droid",
                max_episodes=args.droid_episodes,
                rng=rng,
                add_yaw_aug=False,
            )
            robot_samples.extend(dr_list)
            loaded_episodes += dr_ep

    task_hist = Counter(s["task_type"] for s in robot_samples)
    print(f"[2/4] Built {len(robot_samples)} robot CPT samples from {loaded_episodes} episodes: {dict(task_hist)}")

    print(f"[3/4] Loading {args.num_vlm_samples} VLM co-training samples from {args.vlm_source} ...")
    vlm_samples = load_vlm_samples(
        args.vlm_source,
        num_samples=args.num_vlm_samples,
        cache_dir=Path(args.cache_dir) / "vlm",
    )
    print(f"      Loaded {len(vlm_samples)} VLM samples.")

    all_samples = [*robot_samples, *vlm_samples]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "samples_plan.jsonl"
    with plan_path.open("w") as f:
        for smp in all_samples:
            f.write(json.dumps(_strip_binary_fields(smp), ensure_ascii=False) + "\n")

    print(
        f"[4/4] Packing {len(all_samples)} mixed samples into {args.packed_length}-token BFD shards "
        f"(step-stratified {args.robot_ratio*100:.0f}% robot / {(1-args.robot_ratio)*100:.0f}% VLM) ..."
    )
    tokenizer = load_tokenizer(args.tokenizer)
    stats = pack_cpt_shards(
        all_samples,
        out_dir,
        tokenizer=tokenizer,
        packed_length=args.packed_length,
        robot_ratio=args.robot_ratio,
        max_pixels=args.max_pixels,
    )
    stats["loaded_robot_episodes"] = loaded_episodes
    stats["robot_samples_generated"] = len(robot_samples)
    stats["vlm_samples_loaded"] = len(vlm_samples)
    (out_dir / "pack_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Done! CPT Pack Summary:")
    print(json.dumps(stats, indent=2))
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_ROBODESC_REPO, help="Hugging Face dataset repo ID")
    parser.add_argument(
        "--subset",
        type=str,
        default=DEFAULT_ROBOCOIN_SUBSET,
        help="RoboDesk robocoin embodiment/task subpath",
    )
    parser.add_argument(
        "--droid-subset",
        type=str,
        default=DEFAULT_DROID_SUBSET,
        help="Optional calibrated DROID subpath for 2D-3D pose grounding (empty string disables)",
    )
    parser.add_argument(
        "--robot-dir",
        type=Path,
        default=None,
        help="Optional local LeRobot v2.1 dataset directory (skips HF download)",
    )
    parser.add_argument("--num-episodes", type=int, default=6, help="Number of RoboCoin episodes to process")
    parser.add_argument("--droid-episodes", type=int, default=2, help="Number of calibrated DROID episodes to include")
    parser.add_argument(
        "--vlm-source",
        type=str,
        default=DEFAULT_VLM_REPO,
        help="VLM co-training source: HF repo ID (default: LLaVA-OneVision-1.5-Mid-Training-85M) or local path",
    )
    parser.add_argument("--num-vlm-samples", type=int, default=40, help="Number of VLM samples to mix")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="Qwen/Qwen3.5-9B",
        help="HF tokenizer repo ID or local path (falls back to offline approximation if unavailable)",
    )
    parser.add_argument("--packed-length", type=int, default=16384, help="BFD sequence packing capacity")
    parser.add_argument("--robot-ratio", type=float, default=0.35, help="Target step-stratified robot ratio")
    parser.add_argument("--max-pixels", type=int, default=163840, help="Per-image 32x32 ViT pixel budget")
    parser.add_argument(
        "--download-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MP4 camera videos from RoboDesk and decode real keyframes",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/spar_robodesk_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/spar_cpt_demo_out"))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
