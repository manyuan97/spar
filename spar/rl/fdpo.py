"""Frontier-Discounted Policy Optimization (FDPO) credit assignment & TB-Norm (SPAR Section 3.3 & Appendix A).

Unifies critic-free turn-level credit assignment across sparse binary manipulation tasks
and dense multi-stage tasks with continuous simulator progress ``p_t in [0, 1]``:

  1. **Frontier-Gated Discounted Credit Assignment (Eq. 2)**:
     Let ``m_t = max_{0 <= s <= t} p_s`` be the monotone high-watermark frontier.
     Per-turn shaped reward and exponentially discounted return are:
         ``r_t = I[t == T - 1] * z + beta * ((m_{t+1} - m_t) + eta * min(0, p_{t+1} - p_t))``
         ``G_t = sum_{u=t}^{T-1} gamma^{u - t} * r_u``
     - **Proposition 1 (Strict Oscillation Immunity under gamma < 1)**: any drop-and-regrasp
       cycle yields non-positive return from every turn, and cumulative positive shaping
       across the entire episode is bounded by ``beta``.
     - **Proposition 2 (Exact Binary Sharpness & Failed-Rollout Prefix Preservation)**:
       on pure binary tasks (``p_t = 0`` for ``t < T``, ``p_T = z``), Eq. (2) reduces to
       ``G_t = (1 + beta) * gamma^{T - 1 - t} * z``, rewarding concise completions without
       length-penalty heuristics; on failed multi-stage rollouts, completed early stages
       retain ``G_t > 0`` while post-stall turns receive ``G_t <= 0``.

  2. **Trajectory-Balanced Normalization (TB-Norm, Eq. 3)**:
     Computes group mean ``mu_g`` and standard deviation ``sigma_g`` with exact ``1 / G``
     trajectory weight (preventing long stalled failures from dominating token-pooled stats),
     clamped by a batch-level variance floor ``sigma_tilde_g = max(sigma_g, alpha * sigma_batch)``
     (default ``alpha = 0.5``) to prevent noise amplification on tiny progress increments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class FDPOConfig:
    """Default FDPO hyperparameters from SPAR Section 3.3 & Appendix A."""

    gamma: float = 0.94
    beta: float = 0.5
    eta: float = 1.0
    batch_floor_ratio: float = 0.5
    eps: float = 1e-6


@dataclass(frozen=True)
class RolloutEpisode:
    """Container for one closed-loop rollout inside an on-policy RL group."""

    group_id: str
    progress: tuple[float, ...]
    success: float


def compute_frontier_discounted_returns(
    progress: Sequence[float] | np.ndarray,
    success: float,
    beta: float = 0.5,
    gamma: float = 0.94,
    eta: float = 1.0,
) -> np.ndarray:
    """Compute per-turn FDPO discounted returns ``G_{i,0..T-1}`` (Eq. 2).

    Args:
        progress: Progress values ``p`` in ``[0, 1]``. Accepts either:
            - length ``T + 1`` sequence ``[p_0, p_1, ..., p_T]`` (explicit initial ``p_0``), or
            - length ``T`` post-turn progress ``[p_1, ..., p_T]`` (with implicit ``p_0 = 0.0``),
              controlled by whether ``len(progress)`` includes the initial state. Use
              :func:`compute_frontier_discounted_returns_from_trace` if disambiguation is needed;
              by convention here, ``progress`` has length ``T + 1`` when ``len >= 2`` and callers
              pass explicit ``[p_0, ..., p_T]``.
        success: Binary terminal task success ``z in {0.0, 1.0}``.
        beta: Frontier shaping weight (default ``0.5``).
        gamma: Per-turn temporal discount factor in ``(0, 1]`` (default ``0.94``).
        eta: Regression penalty scale (default ``1.0``).

    Returns:
        1-D ``float64`` numpy array of shape ``(T,)`` containing ``G_{i,t}`` for ``t = 0..T-1``.
    """
    p = np.asarray(progress, dtype=np.float64)
    if p.ndim != 1 or len(p) < 2:
        raise ValueError("progress must be a 1-D sequence [p_0, p_1, ..., p_T] of length >= 2")
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if beta < 0.0 or eta < 0.0:
        raise ValueError("beta and eta must be non-negative")

    num_turns = len(p) - 1
    frontier = np.maximum.accumulate(p)
    rewards = np.zeros(num_turns, dtype=np.float64)

    for t in range(num_turns):
        frontier_gain = max(0.0, float(frontier[t + 1] - frontier[t]))
        regression = min(0.0, float(p[t + 1] - p[t]))
        r_t = beta * (frontier_gain + eta * regression)
        if t == num_turns - 1:
            r_t += float(success)
        rewards[t] = r_t

    returns = np.zeros(num_turns, dtype=np.float64)
    running = 0.0
    for t in range(num_turns - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def group_has_learning_signal(
    episodes: Sequence[RolloutEpisode],
    beta: float = 0.5,
    tol: float = 1e-8,
) -> bool:
    """Return True iff the rollout group has non-zero variance in ``z_i + beta * m_{i,T}``.

    Matches Appendix A: FDPO retains informative partial-progress groups discarded by binary
    RL while cleanly filtering truly degenerate identical groups.
    """
    if len(episodes) < 2:
        return False
    scores = [float(ep.success) + beta * float(max(ep.progress)) for ep in episodes]
    return float(np.var(scores)) > tol


def compute_tb_norm_advantages(
    group_returns: Sequence[np.ndarray],
    sigma_batch: float | None = None,
    batch_floor_ratio: float = 0.5,
    eps: float = 1e-6,
) -> list[np.ndarray]:
    """Compute Trajectory-Balanced Normalized (TB-Norm) turn advantages for one group (Eq. 3).

    Every trajectory ``i`` in the group contributes exact weight ``1 / G`` to both ``mu_g``
    and ``sigma_g`` regardless of turn length ``T_i``:
        ``mu_g = (1/G) * sum_i (1/T_i) * sum_t G_{i,t}``
        ``sigma_g = sqrt((1/G) * sum_i (1/T_i) * sum_t (G_{i,t} - mu_g)^2)``
        ``sigma_tilde_g = max(sigma_g, batch_floor_ratio * sigma_batch, eps)``
        ``A_{i,t} = (G_{i,t} - mu_g) / sigma_tilde_g``
    """
    g = len(group_returns)
    if g == 0:
        return []
    arrays = [np.asarray(r, dtype=np.float64) for r in group_returns]
    for arr in arrays:
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError("Each trajectory return array must be non-empty 1-D")

    traj_means = [float(np.mean(arr)) for arr in arrays]
    mu_g = sum(traj_means) / float(g)

    traj_sq_devs = [float(np.mean((arr - mu_g) ** 2)) for arr in arrays]
    sigma_g = math.sqrt(sum(traj_sq_devs) / float(g))

    floor_val = batch_floor_ratio * float(sigma_batch) if sigma_batch is not None else 0.0
    denom = max(sigma_g, floor_val, eps)
    return [(arr - mu_g) / denom for arr in arrays]


def compute_fdpo_batch_advantages(
    episodes: Sequence[RolloutEpisode],
    cfg: FDPOConfig | None = None,
) -> list[np.ndarray]:
    """End-to-end FDPO advantage calculation across a batch of multi-group rollouts.

    Groups trajectories by ``episode.group_id``, computes frontier-discounted returns ``G_{i,t}``,
    computes the active-group batch standard deviation ``sigma_batch``, and applies TB-Norm with
    batch-floored variance scaling to each group.
    """
    cfg = cfg or FDPOConfig()
    if not episodes:
        return []

    raw_returns = [
        compute_frontier_discounted_returns(
            ep.progress, ep.success, beta=cfg.beta, gamma=cfg.gamma, eta=cfg.eta
        )
        for ep in episodes
    ]

    # Partition episode indices by group_id
    group_to_indices: dict[str, list[int]] = {}
    for idx, ep in enumerate(episodes):
        group_to_indices.setdefault(ep.group_id, []).append(idx)

    # Compute batch-level sigma_batch across active groups using trajectory-balanced weights
    active_group_means: list[float] = []
    active_arrays: list[np.ndarray] = []
    for indices in group_to_indices.values():
        g_eps = [episodes[i] for i in indices]
        if group_has_learning_signal(g_eps, beta=cfg.beta):
            for i in indices:
                active_arrays.append(raw_returns[i])
                active_group_means.append(float(np.mean(raw_returns[i])))

    if active_arrays:
        batch_mu = sum(active_group_means) / float(len(active_group_means))
        sigma_batch = math.sqrt(
            sum(float(np.mean((arr - batch_mu) ** 2)) for arr in active_arrays)
            / float(len(active_arrays))
        )
    else:
        sigma_batch = 0.0

    advantages: list[np.ndarray] = [np.zeros_like(r) for r in raw_returns]
    for indices in group_to_indices.values():
        g_returns = [raw_returns[i] for i in indices]
        g_advs = compute_tb_norm_advantages(
            g_returns,
            sigma_batch=sigma_batch,
            batch_floor_ratio=cfg.batch_floor_ratio,
            eps=cfg.eps,
        )
        for idx, adv in zip(indices, g_advs):
            advantages[idx] = adv

    return advantages
