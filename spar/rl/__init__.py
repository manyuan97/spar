"""Multi-turn Agentic RL: Frontier-Discounted Policy Optimization (FDPO) & SCAH."""
from __future__ import annotations

from typing import Any

from .fdpo import (
    FDPOConfig,
    RolloutEpisode,
    compute_fdpo_batch_advantages,
    compute_frontier_discounted_returns,
    compute_tb_norm_advantages,
    group_has_learning_signal,
)
from .horizon_registry import (
    AdaptiveHorizonTracker,
    SCAHConfig,
    compute_adaptive_binary_cap,
    should_stop_on_progress_stall,
)

__all__ = [
    "AdaptiveHorizonTracker",
    "FDPOAgentLoop",
    "FDPOConfig",
    "FDPOHorizonRegistry",
    "FDPOTrainer",
    "FDPOTrainingRunner",
    "RolloutEpisode",
    "SCAHConfig",
    "compute_adaptive_binary_cap",
    "compute_fdpo_advantages",
    "compute_fdpo_batch_advantages",
    "compute_frontier_discounted_returns",
    "compute_tb_norm_advantages",
    "extract_turn_spans",
    "group_has_learning_signal",
    "should_stop_on_progress_stall",
]

_LAZY_EXPORTS = {
    "compute_fdpo_advantages": ("spar.rl.fdpo_advantages", "compute_fdpo_advantages"),
    "extract_turn_spans": ("spar.rl.fdpo_advantages", "extract_turn_spans"),
    "FDPOTrainer": ("spar.rl.fdpo_trainer", "FDPOTrainer"),
    "FDPOTrainingRunner": ("spar.rl.fdpo_trainer", "FDPOTrainingRunner"),
    "FDPOAgentLoop": ("spar.rl.fdpo_agent_loop", "FDPOAgentLoop"),
    "FDPOHorizonRegistry": ("spar.rl.ray_horizon_registry", "FDPOHorizonRegistry"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
