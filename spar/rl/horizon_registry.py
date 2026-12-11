"""Self-Calibrating Adaptive Horizons (SCAH) for multi-turn RL rollouts (SPAR Appendix A).

Accelerates multi-turn online RL rollout throughput by >2x without truncating legitimate
long-horizon binary tasks:
  - **Progress-emitting tasks**: terminate early when the monotone frontier ``m_t`` fails
    to strictly advance for ``K = 24`` consecutive turns.
  - **Pure binary tasks**: automatically exempt from progress-stagnation stopping and
    instead maintain an online empirical horizon cap
        ``T_max^adapt = max(min_cap, ceil(q_mult * Q_90(T_succ)))``
    once at least ``min_samples = 8`` successful completions have been observed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SCAHConfig:
    """Hyperparameters for Self-Calibrating Adaptive Horizons (SPAR Appendix A)."""

    stall_window_k: int = 24
    stall_eps: float = 1e-4
    binary_min_samples: int = 8
    binary_min_cap: int = 36
    binary_quantile: float = 0.90
    binary_multiplier: float = 1.5


def compute_adaptive_binary_cap(
    successful_turns: Sequence[int],
    default_max_turns: int,
    cfg: SCAHConfig | None = None,
) -> int:
    """Compute ``T_max^adapt = max(36, ceil(1.5 * Q_90(T_succ)))`` for binary tasks.

    Returns ``default_max_turns`` until at least ``cfg.binary_min_samples`` successes are logged.
    Never exceeds ``default_max_turns``.
    """
    cfg = cfg or SCAHConfig()
    if len(successful_turns) < cfg.binary_min_samples:
        return int(default_max_turns)
    q_val = float(np.quantile(np.asarray(successful_turns, dtype=np.float64), cfg.binary_quantile))
    adapt = max(cfg.binary_min_cap, int(math.ceil(cfg.binary_multiplier * q_val)))
    return min(int(default_max_turns), adapt)


def should_stop_on_progress_stall(
    progress_history: Sequence[float],
    task_emits_progress: bool,
    cfg: SCAHConfig | None = None,
) -> bool:
    """Return True if a progress-emitting rollout has stalled without frontier gain for K turns.

    Pure binary tasks (``task_emits_progress=False``) are unconditionally exempt so long
    zero-intermediate-signal tasks are never prematurely truncated.
    """
    if not task_emits_progress:
        return False
    cfg = cfg or SCAHConfig()
    if len(progress_history) <= cfg.stall_window_k:
        return False

    best_val = float(progress_history[0])
    last_advance_idx = 0
    for idx in range(1, len(progress_history)):
        val = float(progress_history[idx])
        if val > best_val + cfg.stall_eps:
            best_val = val
            last_advance_idx = idx

    turns_since_advance = (len(progress_history) - 1) - last_advance_idx
    return turns_since_advance >= cfg.stall_window_k


@dataclass
class AdaptiveHorizonTracker:
    """Per-task online registry classifying progress vs. binary tasks and tracking SCAH caps."""

    default_max_turns: int = 120
    cfg: SCAHConfig = field(default_factory=SCAHConfig)
    _emits_progress: dict[str, bool] = field(default_factory=dict)
    _succ_turns: dict[str, list[int]] = field(default_factory=dict)

    def record_episode(
        self,
        task_name: str,
        progress_history: Sequence[float],
        success: bool,
    ) -> None:
        """Update per-task progress detection and successful horizon statistics."""
        # A task emits dense progress if any pre-terminal progress is strictly in (0, 1)
        if len(progress_history) > 1:
            pre_terminal = progress_history[:-1]
            if any(0.0 + self.cfg.stall_eps < float(p) < 1.0 - self.cfg.stall_eps for p in pre_terminal):
                self._emits_progress[task_name] = True
            else:
                self._emits_progress.setdefault(task_name, False)
        if success:
            turns = max(1, len(progress_history) - 1)
            self._succ_turns.setdefault(task_name, []).append(turns)

    def task_emits_progress(self, task_name: str) -> bool:
        return self._emits_progress.get(task_name, False)

    def get_horizon_cap(self, task_name: str) -> int:
        if self.task_emits_progress(task_name):
            return self.default_max_turns
        return compute_adaptive_binary_cap(
            self._succ_turns.get(task_name, ()),
            default_max_turns=self.default_max_turns,
            cfg=self.cfg,
        )

    def should_terminate(self, task_name: str, progress_history: Sequence[float]) -> bool:
        turns_elapsed = max(0, len(progress_history) - 1)
        if turns_elapsed >= self.get_horizon_cap(task_name):
            return True
        return should_stop_on_progress_stall(
            progress_history,
            task_emits_progress=self.task_emits_progress(task_name),
            cfg=self.cfg,
        )
