"""Zero-dependency Ray actor registry for Online Self-Calibrating Adaptive Horizons (SCAH).

Kept strictly free of ``verl``, ``torch``, and ``spar.rl_engine`` imports so detached Ray
workers import cleanly in <50ms with zero risk of circular imports.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict, deque
from typing import Any

import ray


def compute_adaptive_binary_cap(
    succ_turns: list[int],
    min_samples: int = 8,
    min_cap: int = 36,
    q_mult: float = 1.5,
    quantile: float = 0.90,
) -> int:
    """Return adaptive max turn cap for a binary task (0 means disabled / full budget)."""
    if len(succ_turns) < min_samples:
        return 0
    ordered = sorted(succ_turns)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(quantile * len(ordered))) - 1))
    q_val = ordered[idx]
    return max(min_cap, int(math.ceil(q_mult * q_val)))


@ray.remote(num_cpus=0)
class FDPOHorizonRegistry:
    """Lightweight cluster-wide Ray registry for Online Self-Calibrating Adaptive Horizons (SCAH)."""

    def __init__(
        self,
        min_samples: int = 8,
        min_cap: int = 36,
        q_mult: float = 1.5,
        window: int = 200,
    ) -> None:
        self.min_samples = min_samples
        self.min_cap = min_cap
        self.q_mult = q_mult
        self.dense_tasks: set[str] = set()
        self.succ_turns: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=window))

    def mark_dense(self, task_name: str) -> None:
        if task_name:
            self.dense_tasks.add(task_name)

    def record_episode(self, task_name: str, saw_dense: bool, success: bool, num_turns: int) -> None:
        if not task_name:
            return
        if saw_dense:
            self.dense_tasks.add(task_name)
        if success and num_turns > 0:
            self.succ_turns[task_name].append(int(num_turns))

    def get_policy(self, task_name: str) -> tuple[bool, int]:
        if not task_name:
            return False, 0
        if task_name in self.dense_tasks:
            return True, 0
        cap = compute_adaptive_binary_cap(
            list(self.succ_turns.get(task_name, ())),
            min_samples=self.min_samples,
            min_cap=self.min_cap,
            q_mult=self.q_mult,
        )
        return False, cap

    def snapshot(self) -> dict[str, Any]:
        return {
            "dense_tasks": sorted(self.dense_tasks),
            "binary_caps": {
                k: compute_adaptive_binary_cap(
                    list(v),
                    min_samples=self.min_samples,
                    min_cap=self.min_cap,
                    q_mult=self.q_mult,
                )
                for k, v in self.succ_turns.items()
                if k not in self.dense_tasks
            },
        }


def get_registry_actor(min_samples: int, min_cap: int, q_mult: float):
    ns = os.environ.get("FDPO_HORIZON_NAMESPACE", "fdpo_horizon")
    name = f"fdpo_horizon_registry_{ns}"
    try:
        return FDPOHorizonRegistry.options(
            name=name,
            namespace=ns,
            get_if_exists=True,
            lifetime="detached",
        ).remote(min_samples=min_samples, min_cap=min_cap, q_mult=q_mult)
    except Exception:
        return None
