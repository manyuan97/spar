"""End-to-end tests for the Stage-1 CPT RoboDesk+VLM demo and Stage-2 LIBERO replay formatter."""
from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from examples.data_engine import cpt_robodesk_demo, sft_libero_replay_demo
from spar.data_engine import (
    build_cpt_samples_from_episode,
    build_dual_mode_jsonl_records,
    compact_rpy_delta,
    debounced_open_commands,
    infer_embodiment_spec,
    load_lerobot_episode,
    load_tokenizer,
    load_vlm_samples,
    mirror_libero_instruction,
    pack_cpt_shards,
)
from spar.data_engine.robodesk import rpy_to_matrix
from spar.protocol import parse_action_json


def _make_synthetic_lerobot_dataset(
    root: Path,
    *,
    is_dual: bool = True,
    with_extrinsics: bool = False,
    num_episodes: int = 3,
    n_frames: int = 90,
    fps: float = 30.0,
) -> Path:
    """Create a valid LeRobot v2.1 / RoboDesk-format parquet dataset in ``root``."""
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    state_dim = 20 if is_dual else 10
    cam_features = (
        {
            "observation.images.ext1": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.wrist": {"dtype": "video", "shape": [480, 640, 3]},
        }
        if with_extrinsics
        else {
            "observation.images.cam_high_rgb": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.cam_left_wrist_rgb": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.cam_right_wrist_rgb": {"dtype": "video", "shape": [480, 640, 3]},
        }
    )
    info = {
        "codebase_version": "v2.1",
        "robot_type": "franka_droid" if with_extrinsics else "cobot_magic_dual",
        "total_episodes": num_episodes,
        "fps": fps,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [state_dim]},
            "observation.state.gripper_position": {"dtype": "float32", "shape": [2 if is_dual else 1]},
            **cam_features,
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    # Calibrated pinhole camera facing the workspace (point [0.2..0.5, 0, 0.2] projects to image center)
    e_b2c = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.25],
            [1.0, 0.0, 0.0, 0.60],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    k_mat = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    t = np.linspace(0.0, 1.0, n_frames)
    for ep_idx in range(num_episodes):
        states = []
        grippers = []
        cur_insts = []
        for i in range(n_frames):
            # Smooth L-shaped reach + lift + gripper close at mid-episode (0.0=OPEN, 1.0=CLOSED)
            x = 0.20 + 0.18 * min(1.0, t[i] * 2.0) + 0.02 * ep_idx
            y = 0.05 * math.sin(math.pi * t[i])
            z = 0.25 - 0.10 * min(1.0, t[i] * 2.0) + 0.12 * max(0.0, (t[i] - 0.5) * 2.0)
            rot = rpy_to_matrix([0.0, 0.1 * t[i], 0.25 * t[i]])
            r6 = np.concatenate([rot[:, 0], rot[:, 1]])
            # Gripper closes around t in [0.45, 0.55]
            g_val = float(np.clip((t[i] - 0.45) / 0.10, 0.0, 1.0))

            if is_dual:
                p_r = np.array([0.22 + 0.12 * t[i], -0.15, 0.20 + 0.06 * math.sin(math.pi * t[i])])
                rot_r = rpy_to_matrix([0.0, 0.0, -0.15 * t[i]])
                r6_r = np.concatenate([rot_r[:, 0], rot_r[:, 1]])
                row_s = np.concatenate([[x, y, z], r6, [g_val], p_r, r6_r, [0.0]])
                grippers.append([g_val, 0.0])
            else:
                row_s = np.concatenate([[x, y, z], r6, [g_val]])
                grippers.append([g_val])
            states.append(row_s.astype(np.float32).tolist())
            cur_insts.append("Reach and grasp the target object" if t[i] < 0.55 else "Lift and place the object")

        cols: dict[str, object] = {
            "observation.state": states,
            "observation.state.gripper_position": grippers,
            "episode_index": [ep_idx] * n_frames,
            "frame_index": list(range(n_frames)),
            "timestamp": (np.arange(n_frames) / fps).tolist(),
            "global_instruction": ["Pick up the block and place it cleanly."] * n_frames,
            "current_instruction": cur_insts,
            "scene_description": ["A tabletop workspace with a block in front of the robot arms."] * n_frames,
        }
        if with_extrinsics:
            cols["camera_extrinsics.ext1"] = [e_b2c.reshape(-1).tolist()] * n_frames
            cols["camera_intrinsics.ext1"] = [k_mat.reshape(-1).tolist()] * n_frames

        pq.write_table(pa.table(cols), root / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
    return root


def _make_synthetic_vlm_parquet(root: Path, num_rows: int = 16) -> Path:
    """Create a local LLaVA-OneVision-1.5-style parquet shard with embedded JPEG bytes."""
    root.mkdir(parents=True, exist_ok=True)
    ids, images, captions = [], [], []
    for i in range(num_rows):
        img = Image.new("RGB", (640, 480), color=((i * 37) % 255, (i * 71) % 255, 120))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        ids.append(f"vlm_demo_{i:04d}")
        images.append({"bytes": buf.getvalue(), "path": None})
        captions.append(
            f"Scene {i}: A detailed photograph showing colorful geometric objects arranged neatly on a studio table."
        )
    out = root / "train-00000-of-00001.parquet"
    pq.write_table(pa.table({"id": ids, "image": images, "caption": captions}), out)
    return root


def test_dual_branch_rpy_delta_and_debounced_schmitt_gripper() -> None:
    """Dual-branch SO(3) delta removes +/-pi flips and Schmitt trigger backdates grasp onset."""
    start = (0.1, 0.2, -0.3)
    end_flipped = (0.12 + math.pi, math.pi - 0.25, -0.25 + math.pi)
    dr, dp, dy = compact_rpy_delta(start, end_flipped)
    assert abs(dr - 0.02) < 1e-6
    assert abs(dp - 0.05) < 1e-6
    assert abs(dy - 0.05) < 1e-6

    # Continuous opening drops linearly from 1.0 -> 0.0 between frames 20 and 30, with a short blip at frame 5
    ts = np.arange(60, dtype=np.float64) / 15.0
    opening = np.ones(60, dtype=np.float64)
    opening[5:7] = 0.2  # 0.13s noise blip (< min_hold_s=0.35s) must be filtered out
    opening[20:31] = np.linspace(1.0, 0.0, 11)
    opening[31:] = 0.0
    cmds = debounced_open_commands(opening, ts)
    edges = (np.flatnonzero(np.diff(cmds.astype(np.int8))) + 1).tolist()
    assert len(edges) == 1
    assert 20 <= edges[0] <= 23


def test_cpt_four_tasks_and_16k_bfd_packing_end_to_end(tmp_path: Path) -> None:
    """Verify all 4 CPT task families + VLM mixing + step-stratified 16K BFD Pack-Locality output."""
    dual_dir = _make_synthetic_lerobot_dataset(tmp_path / "robocoin_dual", is_dual=True, with_extrinsics=False)
    droid_dir = _make_synthetic_lerobot_dataset(tmp_path / "droid_cal", is_dual=False, with_extrinsics=True)
    vlm_dir = _make_synthetic_vlm_parquet(tmp_path / "vlm_mirror", num_rows=18)

    rng = random.Random(7)
    robot_samples = []
    for ds_dir, src in ((dual_dir, "robodesk_robocoin"), (droid_dir, "robodesk_droid")):
        pqs = sorted(ds_dir.glob("data/chunk-*/episode_*.parquet"))
        spec, fps, img_wh = infer_embodiment_spec(ds_dir, parquet_columns=pq.read_schema(pqs[0]).names, source=src)
        for pq_p in pqs:
            ep = load_lerobot_episode(ds_dir, pq_p, spec, fps, img_wh=img_wh)
            assert ep is not None
            robot_samples.extend(build_cpt_samples_from_episode(ep, rng=rng, max_mt_windows=2))

    tasks = {s["task_type"] for s in robot_samples}
    assert {"subtask_multiturn", "idm", "multistep_waypoints", "grounding_2d3d"}.issubset(tasks)

    vlm_samples = load_vlm_samples(vlm_dir, num_samples=18)
    assert len(vlm_samples) == 18

    out_dir = tmp_path / "packed_out"
    stats = pack_cpt_shards(
        [*robot_samples, *vlm_samples],
        out_dir,
        tokenizer=load_tokenizer("fallback"),
        packed_length=16384,
        robot_ratio=0.35,
    )
    assert stats["num_docs"] == len(robot_samples) + len(vlm_samples)
    assert stats["robot_rows"] >= 1 and stats["vlm_rows"] >= 1
    assert 0.0 < stats["fill_ratio"] <= 1.0
    assert (out_dir / "part-0000_tokens.data.npy").is_file()
    assert (out_dir / "part-0000_token_types.data.npy").is_file()
    assert (out_dir / "part-0000_frames.bin").is_file()
    assert (out_dir / "part-0000_metas.data").is_file()

    tokens = np.load(out_dir / "part-0000_tokens.data.npy")
    types = np.load(out_dir / "part-0000_token_types.data.npy")
    assert tokens.shape == (stats["num_rows"], 16384)
    assert types.shape == (stats["num_rows"], 16384)
    assert np.any(tokens == -1)  # Document boundary sentinel present
    assert np.any(types == 32)  # Supervised assistant tokens present

    metas = [json.loads(line) for line in (out_dir / "part-0000_metas.data").read_text().splitlines()]
    assert len(metas) == stats["num_rows"]
    for m in metas:
        assert m["cu_seqlens"][0] == 0
        assert m["cu_seqlens"][-1] == m["expanded_tokens"]
        assert m["expanded_tokens"] <= 16384


def test_cpt_cli_local_robot_and_vlm_run(tmp_path: Path) -> None:
    """Exercise ``examples/data_engine/cpt_robodesk_demo.py`` end-to-end via its CLI entrypoint."""
    robot_dir = _make_synthetic_lerobot_dataset(tmp_path / "robot_ds", is_dual=True, with_extrinsics=False, num_episodes=2)
    vlm_dir = _make_synthetic_vlm_parquet(tmp_path / "vlm_ds", num_rows=10)
    out_dir = tmp_path / "cli_out"

    parser = cpt_robodesk_demo.build_parser()
    args = parser.parse_args(
        [
            "--robot-dir",
            str(robot_dir),
            "--num-episodes",
            "2",
            "--vlm-source",
            str(vlm_dir),
            "--num-vlm-samples",
            "10",
            "--tokenizer",
            "fallback",
            "--no-download-videos",
            "--out-dir",
            str(out_dir),
        ]
    )
    stats = cpt_robodesk_demo.run_demo(args)
    assert stats["loaded_robot_episodes"] == 2
    assert stats["vlm_samples_loaded"] == 10
    assert (out_dir / "samples_plan.jsonl").is_file()
    assert (out_dir / "pack_stats.json").is_file()


def test_sft_libero_dual_mode_export_and_jammed_turn_loss_mask() -> None:
    """Verify Think/0-CoT Fast export, visual history preservation, and loss_mask=0 on jammed turns."""
    assert mirror_libero_instruction("pick up the left mug and place on right plate") == (
        "pick up the right mug and place on left plate"
    )

    state0 = {"arm": {"x": 10.0, "y": 0.0, "z": 25.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
    state1 = {"arm": {"x": 15.0, "y": -2.0, "z": 20.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
    state2 = {"arm": {"x": 15.1, "y": -2.0, "z": 19.9, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}

    act_reach = {"arm": {"x": 5.0, "y": -2.0, "z": -5.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    act_jammed = {"arm": {"x": 0.5, "y": 0.0, "z": -3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    act_grasp = {"arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": -8.0}}

    steps = [
        {"frame": 0, "next_frame": 15, "action": act_reach, "outcome": "reached", "mask_loss": False},
        {"frame": 15, "next_frame": 25, "action": act_jammed, "outcome": "stopped", "mask_loss": True},
        {"frame": 25, "next_frame": 40, "action": act_grasp, "outcome": "done", "mask_loss": False},
    ]
    frames = [
        [("agentview", f"images/ep/{t:03d}_agentview.jpg"), ("wrist", f"images/ep/{t:03d}_wrist.jpg")]
        for t in range(3)
    ]

    think_rec, fast_rec = build_dual_mode_jsonl_records(
        episode_id="libero/libero_spatial/demo_task/demo_0",
        instruction="pick up the black bowl",
        turn_states=[state0, state1, state2],
        turn_frames=frames,
        step_records=steps,
        meta={"replay_success": True, "replay_method": "baseline"},
    )

    # All 3 turns and all 6 camera frames preserved in visual history; turn 1 (stopped) masked with loss_mask=0
    for rec in (think_rec, fast_rec):
        assert rec["turn_n"] == 3
        assert rec["supervised_turn_n"] == 2
        assert rec["masked_turn_n"] == 1
        assert rec["image_n"] == 6
        assts = [m for m in rec["messages"] if m["role"] == "assistant"]
        assert [m["loss_mask"] for m in assts] == [1, 0, 1]
        for m in assts:
            parsed = parse_action_json(m["content"])
            assert "arm" in parsed and "gripper" in parsed

    # Think mode has non-empty compact kinematic CoT; Fast mode has empty <think>\n\n</think>
    think_asst0 = [m for m in think_rec["messages"] if m["role"] == "assistant"][0]["content"]
    fast_asst0 = [m for m in fast_rec["messages"] if m["role"] == "assistant"][0]["content"]
    assert "<think>\n\n</think>" not in think_asst0
    assert "<think>\n" in think_asst0 and "</think>" in think_asst0
    assert fast_asst0.startswith("<think>\n\n</think>\n```json\n")


def test_sft_libero_cli_parser() -> None:
    """Verify CLI parser flags for ``examples/data_engine/sft_libero_replay_demo.py``."""
    parser = sft_libero_replay_demo.build_parser()
    args = parser.parse_args(
        ["--libero-demo-dir", "/tmp/libero_spatial", "--num-episodes", "2", "--no-render-images", "--out-dir", "/tmp/out"]
    )
    assert args.num_episodes == 2
    assert args.render_images is False
    with pytest.raises(FileNotFoundError):
        sft_libero_replay_demo.discover_hdf5_files(Path("/tmp/definitely_nonexistent_libero_dir_xyz"), max_files=1)
