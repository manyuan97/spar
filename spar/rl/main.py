"""Hydra entry point for SPAR Stage 3 FDPO Online RL training (``python -m spar.rl.main``)."""
from __future__ import annotations

import hydra
from omegaconf import DictConfig
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device

from spar.rl.fdpo_trainer import FDPOTrainingRunner
from spar.rl_engine.trainer.config import RunConfig


class FDPOTraining:
    """Runs verl PPO/DAPO online RL with SPAR's ``FDPOTrainingRunner`` and ``FDPOAgentLoop``."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def run(self) -> None:
        RunConfig(self.config).prepare()
        auto_set_device(self.config)
        validate_config(
            config=self.config,
            use_reference_policy=need_reference_policy(self.config),
            use_critic=need_critic(self.config),
        )
        run_ppo(self.config, task_runner_class=FDPOTrainingRunner)


@hydra.main(config_path="../rl_engine/configs", config_name="training", version_base=None)
def main(config: DictConfig) -> None:
    FDPOTraining(config).run()


if __name__ == "__main__":
    main()
