from __future__ import annotations

import os
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spar.rl_engine.envs.robodojo.controller import MotionController
from spar.rl_engine.envs.robodojo.kit_runtime import KitRuntime
from spar.rl_engine.sim.env import EpisodeLost, StatefulEnv
from spar.rl_engine.sim.schemas import EnvResult, ServerContext

if TYPE_CHECKING:
    from spar.rl_engine.sim.process import SimulatorProcess


class RoboDojoEnv(StatefulEnv):
    """Runtime adapter for the official RoboDojo benchmark inside an Isaac Sim App process.

    Install RoboDojo from its official repository and point ``ROBODOJO_ROOT`` at the checkout.
    """

    CAMERA_NAME_BY_KEY = {"cam_head": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
    POLICY_NAME = "external"
    SERVER_RESOURCES = {"num_cpus": 0, "num_gpus": 1, "resources": {"robodojo": 1}}
    START_TIMEOUT_S = 1800.0
    SCHEMA = MotionController.SCHEMA
    CAMERAS = tuple(CAMERA_NAME_BY_KEY.values())
    ENVIRONMENT_PROMPT = Path(__file__).with_name("environment_prompt.md").read_text().strip()
    LOG_KEYS = ("env_end_reason",)
    OPEN_TIMEOUT_S = 660.0
    STEP_TIMEOUT_S = 260.0

    app = None

    def __init__(
        self,
        task_name: str,
        config_name: str,
        layout_set: int,
        layout_id: int,
        random_seed: int,
        return_images: bool = True,
    ) -> None:
        self.task = task_name
        self.config_name = config_name
        self.layout_set = int(layout_set)
        self.layout_id = int(layout_id)
        self.random_seed = int(random_seed)
        self.return_images = return_images

        self.env: Any = None
        self.controller: MotionController | None = None
        self.observation: dict[str, Any] | None = None
        self.scene_broken = False

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int:
        # Optional explicit cap for heterogeneous simulator fleets
        if os.environ.get("ROBODOJO_TOTAL_CAPACITY"):
            return int(os.environ["ROBODOJO_TOTAL_CAPACITY"])
        return int(config["server_n"]) * int(config["apps_per_gpu"])

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        from spar.rl_engine.envs.robodojo.apps import RoboDojoApps

        return RoboDojoApps(context).setup_apps()

    @classmethod
    @contextmanager
    def process_context(cls, context_args: list[str]) -> Iterator[None]:
        with KitRuntime(context_args).running() as app:
            cls.app = app
            yield

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return env_args["task_name"]

    def open(self) -> EnvResult:
        """Build and reset the official RoboDojo scene and return its initial observation."""
        from src.eval_client import eval_env
        from src.eval_client.physx_warning_monitor import PhysXBrokenError
        from utils.cluttered_generator import UnStableError

        eval_env.WsModelClient = lambda **kwargs: types.SimpleNamespace(call=lambda **kwargs: None)
        self.env = eval_env.create_eval_env(self._config(), self.app)
        self.env._stream_vision = lambda env_idx, frame: None

        try:
            self.env.reset(seed=[self.layout_id])
        except (PhysXBrokenError, UnStableError) as exc:
            message = f"RoboDojo unstable layout {self.task} set {self.layout_set} id {self.layout_id}: {exc}"
            raise EpisodeLost(message) from exc

        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        if self.env.is_episode_end():
            raise RuntimeError("reset produced a terminal or invalid initial scene")

        self.observation = self._observe()
        self.controller = MotionController(self.env, self.observation)
        return self._result(None, None)

    def step(self, action: dict[str, dict[str, float]]) -> EnvResult:
        """Execute one delta-EEF action and return the resulting observation and progress."""
        from src.eval_client.physx_warning_monitor import PhysXBrokenError

        try:
            outcome = self.controller.move(action)
            if outcome != "done":
                self.observation = self._observe()
        except PhysXBrokenError:
            outcome, self.scene_broken = "done", True

        return self._result(action, outcome)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()

    def _config(self) -> Any:
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from omegaconf import OmegaConf
        from task.RoboDojo import task_registry
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, self.config_name + ".yml"))
        eval_cfg.update(
            task_name=self.task,
            num_envs=1,
            device_id=0,
            eval_batch=False,
            policy_name=self.POLICY_NAME,
            seed=self.layout_set,
            physx_monitor_enabled=True,
            eval_num=1,
        )

        config = {
            name: load_yaml(os.path.join(ENV_CONFIG_PATH, name, eval_cfg["config"][name] + ".yml"))
            for name in ("sim", "scene", "camera", "robot")
        }
        config["task_env"] = load_yaml(
            task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), self.task)
        )
        config["eval_cfg"] = eval_cfg
        config["deploy_cfg"] = {"policy_name": self.POLICY_NAME, "port": 0, "host": "127.0.0.1"}
        config = OmegaConf.create(config)
        config.sim.scene.num_envs = 1

        config = process_randomization(config)
        config, _ = process_config(config, task_name=self.task)
        OmegaConf.update(config, "camera.default_frequency", config.eval_cfg.observation.collect_freq, force_add=True)
        config.sim.seed = [self.random_seed]
        return config

    def _observe(self) -> dict[str, Any]:
        from env.camera_manager.capture.render_sync import dispatcher_time

        previous_frame_time = dispatcher_time()
        observation = self.env.get_obs()
        if dispatcher_time() in (None, previous_frame_time):
            raise RuntimeError("the camera dispatcher delivered no new frame")
        return observation

    def _extract_process_score(self) -> float | None:
        if self.env is None or not hasattr(self.env, "get_score"):
            return None
        try:
            score = self.env.get_score()
            if isinstance(score, (list, tuple)):
                score = score[0]
            if hasattr(score, "item"):
                score = score.item()
            return float(score)
        except Exception:
            return None

    def _result(self, action: dict[str, Any] | None, outcome: str | None) -> EnvResult:
        from PIL import Image

        env = self.env
        scene_unstable = self.scene_broken or 0 in env.unstable_envs
        done = bool(env.end_flag[0]) or scene_unstable
        success = done and not scene_unstable and bool(env.success[0])
        if scene_unstable:
            env_end_reason = "unstable"
        elif success:
            env_end_reason = "success"
        elif done and env.take_action_cnt[0] >= env.step_lim:
            env_end_reason = "time_limit"
        elif done:
            env_end_reason = "task_failure"
        else:
            env_end_reason = None

        if action is None:
            actions, outcome = [], None
        else:
            actions, outcome = [action], "done" if done else outcome

        result: dict[str, Any] = {
            "images": None
            if done or not self.return_images
            else [Image.fromarray(self.observation["vision"][key]["color"]) for key in self.CAMERA_NAME_BY_KEY],
            "state": None if self.scene_broken else self.controller.state(),
            "actions": actions,
            "rewards": [float(success)] * len(actions),
            "done": done,
            "executed": len(actions),
            "outcome": outcome,
            "instruction": str(self.observation["instruction"]),
            "env_end_reason": env_end_reason,
        }
        process_score = None if scene_unstable else self._extract_process_score()
        if process_score is not None:
            result["process_score"] = process_score
        return result
