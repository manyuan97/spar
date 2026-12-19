"""Comprehensive regression tests for SPAR evaluators, configs, and training-data alignment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from examples.eval import eval_calvin, eval_libero, eval_robodojo, eval_robotwin2, eval_vlm16
from spar.data_engine import libero_replay
from spar.rl_engine.envs.libero_plus.noise import SensorNoise
from spar.rl_engine.sim.env import EpisodeLost
from spar.training import sft_tokens

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# P0-1: RoboDojo EpisodeDataset loader, defaults, and live RoboDojoEnv wiring
# ---------------------------------------------------------------------------
def test_robodojo_episode_configs_and_defaults(tmp_path: Path) -> None:
    all54_path = REPO_ROOT / "spar/rl_engine/envs/robodojo/configs/all54_set0_432.json"
    full2092_path = REPO_ROOT / "spar/rl_engine/envs/robodojo/configs/all54_set0_full2092.json"
    pa_path = REPO_ROOT / "spar/rl_engine/envs/robodojo/configs/pickup_align_all.json"

    specs_432 = eval_robodojo.load_episode_specs(all54_path)
    assert len(specs_432) == 432
    assert len({s["task_name"] for s in specs_432}) == 54
    assert all(s["layout_set"] == 0 and s["config_name"] == "arx_x5" for s in specs_432)

    specs_2092 = eval_robodojo.load_episode_specs(full2092_path)
    assert len(specs_2092) == 2092
    assert len({s["task_name"] for s in specs_2092}) == 54
    assert all(s["layout_set"] == 0 and s["config_name"] == "arx_x5" for s in specs_2092)

    specs_pa = eval_robodojo.load_episode_specs(pa_path)
    assert len(specs_pa) == 328
    assert {s["task_name"] for s in specs_pa} == {"general_pickup", "align_blocks"}

    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps([{"task_name": "align_blocks", "layout_set": 0, "layout_id": 0}]), encoding="utf-8")
    assert len(eval_robodojo.load_episode_specs(flat_path)) == 1

    args = eval_robodojo.build_arg_parser().parse_args([])
    assert args.run_mode == "live"
    assert args.temperature == 0.5
    assert args.top_p == 0.95
    assert args.config_name == "arx_x5"
    assert args.max_turns == 0
    assert args.compact_window == 0


def test_robodojo_live_episode_wiring_and_unstable_handling() -> None:
    img = Image.new("RGB", (64, 48), color=(100, 120, 140))
    dummy_state = {
        "left_arm": {"x": 25.0, "y": 30.0, "z": 16.0, "roll": -1.57, "pitch": 0.0, "yaw": 1.57},
        "right_arm": {"x": 25.0, "y": -30.0, "z": 16.0, "roll": -1.57, "pitch": 0.0, "yaw": 1.57},
        "left_gripper": {"width": 8.8},
        "right_gripper": {"width": 8.8},
    }
    dummy_action = {
        "left_arm": {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }

    class MockRoboDojoEnv:
        def __init__(self) -> None:
            self.opened = False
            self.closed = False
            self.steps = 0

        def open(self) -> dict[str, Any]:
            self.opened = True
            return {
                "images": [img, img, img],
                "state": dummy_state,
                "instruction": "Stack the three bowls together.",
                "done": False,
                "rewards": [],
                "env_end_reason": None,
            }

        def step(self, action: dict[str, Any]) -> dict[str, Any]:
            assert action == dummy_action
            self.steps += 1
            done = self.steps >= 2
            return {
                "images": None if done else [img, img, img],
                "state": dummy_state,
                "instruction": "Stack the three bowls together.",
                "done": done,
                "rewards": [1.0] if done else [0.0],
                "env_end_reason": "success" if done else None,
            }

        def close(self) -> None:
            self.closed = True

    seen_instr: list[str] = []
    seen_cams: list[list[str]] = []

    class MockClient:
        def step(self, state: dict[str, Any], frames: list[tuple[str, Any]]):
            assert state == dummy_state
            seen_cams.append([name for name, _ in frames])
            return dummy_action, "```json\n{}\n```", {"latency_ms": 25.0}

    def factory(instr: str) -> MockClient:
        seen_instr.append(instr)
        return MockClient()

    env = MockRoboDojoEnv()
    spec = {"task_name": "stack_bowls", "config_name": "arx_x5", "layout_set": 0, "layout_id": 0, "random_seed": 0}
    rec = eval_robodojo.run_live_robodojo_episode(env, spec, factory, max_turns=0)
    assert env.opened and env.closed and env.steps == 2
    assert seen_instr == ["Stack the three bowls together."]
    assert seen_cams == [["head", "left_wrist", "right_wrist"], ["head", "left_wrist", "right_wrist"]]
    assert rec["success"] is True and rec["completed"] is True and rec["num_turns"] == 2

    class UnstableMockEnv:
        def __init__(self) -> None:
            self.closed = False

        def open(self) -> dict[str, Any]:
            raise EpisodeLost("physx broken")

        def close(self) -> None:
            self.closed = True

    uenv = UnstableMockEnv()
    urec = eval_robodojo.run_live_robodojo_episode(uenv, spec, factory)
    assert uenv.closed and urec["completed"] is False and urec["success"] is False

    summary = eval_robodojo.summarize_live_robodojo(
        [rec, urec],
        argparse.Namespace(mode="fast", served_name="spar-9b", temperature=0.5, top_p=0.95, max_turns=0, compact_window=0),
    )
    assert summary["total_expected"] == 2
    assert summary["total_completed"] == 1
    assert summary["overall_sr_completed_pct"] == 100.0
    assert summary["overall_sr_conservative_pct"] == 50.0
    assert summary["nonzero_tasks"] == 1


# ---------------------------------------------------------------------------
# P0-2 / P0-3 / P0-4: LIBERO, LIBERO-Pro, and LIBERO-Plus fixes
# ---------------------------------------------------------------------------
def test_libero_pro_bddl_instruction_step_map_configs_and_macro_avg() -> None:
    assert eval_libero.max_steps_for_suite("libero_10_lan") == 520
    assert eval_libero.max_steps_for_suite("libero_spatial_swap") == 220
    assert eval_libero.max_steps_for_suite("libero_object_object") == 280
    assert eval_libero.max_steps_for_suite("libero_goal_task") == 300
    assert eval_libero.benchmark_name_for_episode("libero_10", "lan") == "libero_10_lan"
    assert eval_libero.benchmark_name_for_episode("libero_10", "none") == "libero_10"

    # BDDL reader must be invoked for lan/task and NOT for none/object/swap
    called: list[str] = []

    def fake_bddl(path: str) -> dict[str, str]:
        called.append(path)
        return {"language_instruction": "rephrased bddl task instruction"}

    assert eval_libero.extract_libero_pro_instruction("lan", "/p/t.bddl", "orig", bddl_reader=fake_bddl) == (
        "rephrased bddl task instruction"
    )
    assert eval_libero.extract_libero_pro_instruction("task", "/p/t2.bddl", "orig", bddl_reader=fake_bddl) == (
        "rephrased bddl task instruction"
    )
    assert eval_libero.extract_libero_pro_instruction("swap", "/p/t3.bddl", "orig", bddl_reader=fake_bddl) == "orig"
    assert called == ["/p/t.bddl", "/p/t2.bddl"]

    # Shipped configs & bad_tasks.json
    pro_bad = REPO_ROOT / "spar/rl_engine/envs/libero_pro/configs/bad_tasks.json"
    pro_1510 = REPO_ROOT / "spar/rl_engine/envs/libero_pro/configs/libero_pro_1510.json"
    pro_1910 = REPO_ROOT / "spar/rl_engine/envs/libero_pro/configs/libero_pro_1910.json"
    eps_1510 = eval_libero.load_libero_episodes_json(pro_1510)
    eps_1910 = eval_libero.load_libero_episodes_json(pro_1910)
    assert len(eps_1510) == 1510
    assert len(eps_1910) == 1910
    assert len(eval_libero.filter_bad_episodes(eps_1510, pro_bad)) == 1510
    assert len(eval_libero.filter_bad_episodes(eps_1910, pro_bad)) == 1910
    assert all(e["perturbation"] != "none" for e in eps_1510)

    # 4-perturbation macro-average excludes `none`
    mock_rows = (
        [{"suite": "libero_spatial", "perturbation": "none", "success": True, "turn_latencies_ms": [10.0]}] * 10
        + [{"suite": "libero_spatial", "perturbation": "lan", "success": i < 9, "turn_latencies_ms": [10.0]} for i in range(10)]
        + [{"suite": "libero_spatial", "perturbation": "object", "success": i < 8, "turn_latencies_ms": [10.0]} for i in range(10)]
        + [{"suite": "libero_spatial", "perturbation": "swap", "success": i < 6, "turn_latencies_ms": [10.0]} for i in range(10)]
        + [{"suite": "libero_spatial", "perturbation": "task", "success": i < 7, "turn_latencies_ms": [10.0]} for i in range(10)]
    )
    summary = eval_libero.summarize_libero_results(mock_rows, benchmark_variant="libero_pro")
    assert summary["ood_4pert_macro_sr_pct"] == 75.0  # mean(90, 80, 60, 70), excluding none=100
    assert summary["ood_4pert_episodes"] == 40


def test_libero_plus_instruction_prompt_noise_and_strat1400() -> None:
    # Strip variant suffixes on non-language categories; keep language rewrite intact
    raw_name = "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_view_15_5_100_0_0_initstate_0_noise_12"
    assert eval_libero.extract_libero_plus_instruction(raw_name, "polluted text", category="noise") == (
        "turn on the stove and put the moka pot on it"
    )
    assert eval_libero.extract_libero_plus_instruction(raw_name, "switch on the burner", category="language") == (
        "switch on the burner"
    )

    # Rotated camera strips fixed +x/+y axis clause from agentview prompt
    std_prompt = eval_libero.format_libero_env_prompt(standard_camera=True)
    rot_prompt = eval_libero.format_libero_env_prompt(standard_camera=False)
    assert "+x points toward the bottom" in std_prompt
    assert "+x points toward the bottom" not in rot_prompt
    assert rot_prompt.startswith("- agentview: a fixed camera.")

    # Shipped strat1400 & bad_tasks.json
    plus_bad = REPO_ROOT / "spar/rl_engine/envs/libero_plus/configs/bad_tasks.json"
    plus_1400 = REPO_ROOT / "spar/rl_engine/envs/libero_plus/configs/libero_plus_strat1400.json"
    eps_1400 = eval_libero.load_libero_episodes_json(plus_1400)
    assert len(eps_1400) == 1400
    assert len({e["category"] for e in eps_1400}) == 7
    assert len(eval_libero.filter_bad_episodes(eps_1400, plus_bad)) == 1400

    # Deterministic SensorNoise (fog: pure numpy, no external C lib required)
    frame = np.full((256, 256, 3), 128, dtype=np.uint8)
    out1 = SensorNoise(31, frame, np.random.default_rng(42)).apply()
    out2 = SensorNoise(31, frame, np.random.default_rng(42)).apply()
    assert out1.shape == frame.shape and out1.dtype == np.uint8
    assert np.array_equal(out1, out2)

    # Paper-aligned LIBERO CLI defaults
    args = eval_libero.build_arg_parser().parse_args([])
    assert args.max_turns == 0
    assert args.temperature == 0.2
    assert args.top_p == 0.95
    assert args.camera_size == 512


# ---------------------------------------------------------------------------
# P0-5: RoboTwin 2.0, CALVIN, and VLM-16 CLI & math/parser tests
# ---------------------------------------------------------------------------
def test_robotwin2_calvin_and_vlm16_cli_and_helpers() -> None:
    # RoboTwin 2.0 defaults & kinematics round-trip
    rt_args = eval_robotwin2.build_arg_parser().parse_args([])
    assert rt_args.task_config == "demo_clean"
    assert rt_args.episodes_per_task == 10
    assert rt_args.start_seed == 100000
    assert rt_args.max_turns == 45
    assert rt_args.temperature == 0.2
    assert len(rt_args.tasks.split(",")) == 10
    rt_rand = eval_robotwin2.build_arg_parser().parse_args(["--mode", "demo_randomized"])
    assert rt_rand.task_config == "demo_randomized"

    arm_q = {"x": 26.0, "y": 30.6, "z": 16.0, "roll": -1.57, "pitch": 0.05, "yaw": 1.59}
    ee_pose = eval_robotwin2.spar_arm_to_robotwin_tcp_pose(arm_q)
    recovered = eval_robotwin2.robotwin_ee_pose_to_spar(ee_pose)
    for k, v in arm_q.items():
        assert abs(recovered[k] - v) < 1e-6

    # CALVIN defaults & helpers
    cal_args = eval_calvin.build_arg_parser().parse_args([])
    assert cal_args.num_sequences == 100
    assert cal_args.max_turns == 45
    assert cal_args.max_phys_steps == 360
    assert cal_args.temperature == 0.2
    rob_obs, scene_obs = eval_calvin.get_env_state_for_initial_condition(
        {"slider": "left", "drawer": "closed", "lightbulb": 1, "led": 0, "red_block": "table", "blue_block": "slider_right", "pink_block": "table"}
    )
    assert rob_obs.shape == (15,) and scene_obs.shape == (24,)
    st, _, _, width = eval_calvin.obs_to_spar_state({"robot_obs": rob_obs})
    assert "arm" in st and abs(width - 8.0) < 0.05
    cal_sum = eval_calvin.summarize_calvin_chains([{"chain_len": 2}, {"chain_len": 1}, {"chain_len": 0}, {"chain_len": 3}])
    assert cal_sum["avg_len"] == 1.5
    assert cal_sum["chain_success_rates_pct"]["1"] == 75.0

    # VLM-16 defaults, pointing normalization, bbox IoU, and JSON-leak detector
    vlm_args = eval_vlm16.build_arg_parser().parse_args([])
    assert vlm_args.tasks == "all"
    assert vlm_args.max_new_tokens == 512
    assert len(eval_vlm16.VLM16_BENCHMARKS) == 16

    norm_json, pts = eval_vlm16.normalize_point_tags("The handle is at <point>512.5 340</point>.")
    assert pts == [[512.5, 340.0]]
    assert json.loads(norm_json) == [{"point_2d": [512.5, 340.0]}]
    assert eval_vlm16.extract_mcq_choice("Answer: (C)") == "C"
    assert eval_vlm16.compute_iou_1000(eval_vlm16.extract_bbox_1000("<bbox>100, 200, 500, 600</bbox>"), [100, 200, 500, 600]) == pytest.approx(1.0)
    assert eval_vlm16.detect_json_action_leak('```json\n{"arm": {"x": 1}}\n```') is True
    assert eval_vlm16.detect_json_action_leak("The answer is B.") is False


# ---------------------------------------------------------------------------
# P1-1: Data Engine <-> EpisodeSFTDataset / sft_tokens alignment
# ---------------------------------------------------------------------------
def test_data_engine_and_sft_tokens_alignment() -> None:
    assert libero_replay.FRAME_SIZE == 512

    state = {"arm": {"x": 10.0, "y": 0.0, "z": 25.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 8.0}}
    act = {"arm": {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
    steps = [
        {"action": act, "outcome": "reached", "mask_loss": False},
        {"action": act, "outcome": "stopped", "mask_loss": True},
    ]
    frames = [[("agentview", "000_a.jpg"), ("wrist", "000_w.jpg")], [("agentview", "001_a.jpg"), ("wrist", "001_w.jpg")]]

    think_rec, fast_rec = libero_replay.build_dual_mode_jsonl_records(
        episode_id="libero/ep0",
        instruction="pick up the mug",
        turn_states=[state, state],
        turn_frames=frames,
        step_records=steps,
        meta={"replay_success": True},
    )

    assert think_rec["enable_thinking"] is True
    assert fast_rec["enable_thinking"] is False
    assert think_rec["meta"]["masked_turns"] == [1]
    assert fast_rec["meta"]["masked_turns"] == [1]
    assert "## OBSERVATION" in think_rec["messages"][0]["content"]
    assert not think_rec["messages"][1]["content"][0]["text"].startswith("Measured state:")

    # sft_tokens must respect BOTH meta.masked_turns AND per-message loss_mask fallback
    assert sft_tokens._masked_turn_indices(think_rec) == {1}
    legacy_rec = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u0"},
            {"role": "assistant", "content": "a0", "loss_mask": 1},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1", "loss_mask": 0},
        ]
    }
    assert sft_tokens._masked_turn_indices(legacy_rec) == {1}

    # sft_tokens must cleanly unwrap inline <think>...</think> without double-wrapping
    seg_fast = sft_tokens._format_assistant_segment({"content": '<think>\n\n</think>\n```json\n{"arm": {}}\n```'}, enable_thinking=False)
    assert seg_fast == '```json\n{"arm": {}}\n```<|im_end|>'
    seg_think = sft_tokens._format_assistant_segment({"content": '<think>\nMove right.\n</think>\n```json\n{"arm": {}}\n```'}, enable_thinking=True)
    assert seg_think == 'Move right.\n</think>\n\n```json\n{"arm": {}}\n```<|im_end|>'


# ---------------------------------------------------------------------------
# P1-3: Standalone A_log FP32 WorkerExtension (zero verl dependency)
# ---------------------------------------------------------------------------
def test_standalone_fp32_worker_extension_alog_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    import torch
    from spar.rl_engine.rollout.vllm_patches import Fp32Modules, Fp32ModulesWorkerExtension

    class TinyDeltaNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn_A_log = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
            self.proj = torch.nn.Linear(4, 4, bias=False).to(dtype=torch.bfloat16)

    fake_loader = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    fake_loader.initialize_model = lambda *a, **kw: TinyDeltaNet()
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor", types.ModuleType("vllm.model_executor"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", types.ModuleType("vllm.model_executor.model_loader"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", fake_loader)
    sys.modules["vllm.model_executor.model_loader"].base_loader = fake_loader

    monkeypatch.setenv(Fp32Modules.ENV, "A_log")

    class FakeWorkerBase:
        def __init__(self, vllm_config=None) -> None:
            self.vllm_config = vllm_config

    class FakeWorker(FakeWorkerBase):
        pass

    FakeWorker.__bases__ = FakeWorker.__bases__ + (Fp32ModulesWorkerExtension,)
    worker = FakeWorker(vllm_config="mock")
    assert worker.vllm_config == "mock"

    model = fake_loader.initialize_model()
    assert model.linear_attn_A_log.dtype == torch.float32
    assert model.proj.weight.dtype == torch.bfloat16
