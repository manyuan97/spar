#!/usr/bin/env python3
"""Stage-2 SFT LIBERO Setpoint Segmentation + Live MuJoCo Closed-Loop Replay Demo.

Demonstrates the end-to-end SPAR Stage-2 verified-replay SFT data engine on raw LIBERO HDF5
demonstrations:
  1. Loads raw LIBERO HDF5 episodes from ``--libero-demo-dir`` (official LIBERO downloads).
  2. Runs 4-stage geometry-preserving setpoint tokenization (dual-branch SO(3) unwrapping,
     chord/SLERP-bounded segmentation, gripper onset backdating, stationary compression).
  3. Executes live MuJoCo closed-loop replay via a decoupled OSC MotionController (with
     contact-normal waypoint recovery on baseline misses) and discards failed replays.
  4. Marks contact-jammed / stalled recovery turns with ``loss_mask = 0`` while preserving
     their rendered camera observations in the multi-turn history.
  5. Exports verified episodes into paired Think (compact kinematic CoT) and 0-CoT Fast JSONL.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from spar.data_engine.libero_replay import (
    FRAME_SIZE,
    adapt_recorded_bddl,
    ensure_libero_config,
    mirror_libero_instruction,
    open_render_scene,
    relocate_model_xml,
    replay_and_export_libero_episode,
    resolve_bddl_path,
)
from spar.data_engine.robodesk import MultiArmLabelConfig


def discover_hdf5_files(demo_dir: Path, max_files: int) -> list[Path]:
    if demo_dir.is_file():
        return [demo_dir]
    files = sorted(demo_dir.rglob("*_demo.hdf5"))
    if not files:
        files = sorted(demo_dir.rglob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No LIBERO HDF5 demonstration files found under {demo_dir}")
    return files[: max(1, max_files)]


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    import h5py

    os.environ.setdefault("MUJOCO_GL", "egl")
    ensure_libero_config(demo_dir=args.libero_demo_dir)

    hdf5_files = discover_hdf5_files(args.libero_demo_dir, args.max_files)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_cfg = MultiArmLabelConfig(
        chord_tol_cm=args.chord_tol_cm,
        chord_tol_rad=0.10,
        max_step_cm=args.max_step_cm,
        max_step_rad=1.6,
    )

    think_records: list[dict[str, Any]] = []
    fast_records: list[dict[str, Any]] = []
    episode_reports: list[dict[str, Any]] = []

    with ExitStack() as stack:
        tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        renderers: dict[Path, Any] = {}

        for hdf5_path in hdf5_files:
            suite = args.suite or hdf5_path.parent.name
            stem = hdf5_path.name.removesuffix("_demo.hdf5").removesuffix(".hdf5")
            h5 = stack.enter_context(h5py.File(hdf5_path, "r"))
            data = h5["data"]
            bddl_base = resolve_bddl_path(str(data.attrs["bddl_file_name"]))
            raw_inst = str(json.loads(data.attrs["problem_info"])["language_instruction"])
            instruction = mirror_libero_instruction(raw_inst)

            demo_names = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))[: args.num_episodes]
            print(f"[LIBERO] {suite}/{stem}: testing {len(demo_names)} episodes | instruction='{instruction}'")

            for demo_name in demo_names:
                group = data[demo_name]
                model_xml = relocate_model_xml(group.attrs["model_file"])
                bddl_task = adapt_recorded_bddl(bddl_base, model_xml, tmp_dir)

                render_scene = None
                if args.render_images:
                    if bddl_task not in renderers:
                        renderers[bddl_task] = stack.enter_context(
                            closing(open_render_scene(bddl_task, frame_size=args.frame_size))
                        )
                    render_scene = renderers[bddl_task]

                ep_id = f"libero/{suite}/{stem}/{demo_name}"
                rep = replay_and_export_libero_episode(
                    group=group,
                    bddl_path=bddl_task,
                    model_xml=model_xml,
                    suite=suite,
                    episode_id=ep_id,
                    instruction=instruction,
                    label_config=label_cfg,
                    offset_cm=args.offset_cm,
                    render_scene=render_scene,
                    out_dir=out_dir if args.render_images else None,
                )

                think_rec = rep.pop("think_record")
                fast_rec = rep.pop("fast_record")
                episode_reports.append(rep)

                status = "VERIFIED" if rep["replay_success"] else "DISCARDED"
                print(
                    f"  - {demo_name}: {status} (method={rep['replay_method']}, "
                    f"raw_frames={rep['raw_frame_n']} -> turns={rep['replay_turn_n']}, "
                    f"native_steps={rep['replay_native_step_n']}, masked_turns={rep['masked_turn_n']})"
                )

                if rep["replay_success"] and think_rec is not None and fast_rec is not None:
                    think_records.append(think_rec)
                    fast_records.append(fast_rec)

    think_path = out_dir / "libero_think.jsonl"
    fast_path = out_dir / "libero_fast.jsonl"
    with think_path.open("w") as ft:
        for row in think_records:
            ft.write(json.dumps(row, ensure_ascii=False) + "\n")
    with fast_path.open("w") as ff:
        for row in fast_records:
            ff.write(json.dumps(row, ensure_ascii=False) + "\n")

    tested = len(episode_reports)
    verified = len(think_records)
    total_raw_frames = sum(r["raw_frame_n"] for r in episode_reports if r["replay_success"])
    total_turns = sum(r["replay_turn_n"] for r in episode_reports if r["replay_success"])
    total_masked = sum(r["masked_turn_n"] for r in episode_reports if r["replay_success"])

    summary = {
        "episodes_tested": tested,
        "episodes_verified": verified,
        "episodes_discarded": tested - verified,
        "replay_success_rate": round(verified / max(1, tested), 4),
        "verified_raw_frames": total_raw_frames,
        "verified_turns": total_turns,
        "compression_ratio": round(total_raw_frames / max(1, total_turns), 2),
        "masked_jammed_turns": total_masked,
        "supervised_turns": total_turns - total_masked,
        "think_jsonl": str(think_path),
        "fast_jsonl": str(fast_path),
        "episodes": episode_reports,
    }
    (out_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Done! LIBERO SFT Replay Summary:")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--libero-demo-dir",
        type=Path,
        required=True,
        help="Path to a LIBERO HDF5 demo file or directory containing *_demo.hdf5 files",
    )
    parser.add_argument("--suite", type=str, default=None, help="LIBERO suite name (default: parent dir name)")
    parser.add_argument("--max-files", type=int, default=1, help="Maximum number of HDF5 task files to process")
    parser.add_argument("--num-episodes", type=int, default=3, help="Number of demonstrations per HDF5 file")
    parser.add_argument("--chord-tol-cm", type=float, default=0.5, help="Positional chord error tolerance (cm)")
    parser.add_argument("--max-step-cm", type=float, default=8.0, help="Maximum macro-step arm displacement (cm)")
    parser.add_argument("--offset-cm", type=float, default=0.5, help="Contact-normal recovery offset (cm)")
    parser.add_argument("--frame-size", type=int, default=FRAME_SIZE, help="Rendered camera image size (px)")
    parser.add_argument(
        "--render-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render pre-action agentview and wrist RGB frames from MuJoCo",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/spar_sft_demo_out"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
