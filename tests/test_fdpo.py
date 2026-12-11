"""Unit tests verifying FDPO Propositions 1 & 2, TB-Norm, and SCAH (SPAR Section 3.3 & Appendix A)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from spar.rl import (
    AdaptiveHorizonTracker,
    FDPOConfig,
    RolloutEpisode,
    SCAHConfig,
    compute_adaptive_binary_cap,
    compute_fdpo_batch_advantages,
    compute_frontier_discounted_returns,
    compute_tb_norm_advantages,
    group_has_learning_signal,
    should_stop_on_progress_stall,
)


def test_proposition_1_strict_oscillation_immunity() -> None:
    """Any drop-and-regrasp cycle yields <= 0 return from every turn under gamma < 1."""
    # Starts at progress 0.5, drops to 0.1, re-grasps back to 0.5, fails at end (z=0)
    progress = [0.5, 0.5, 0.1, 0.3, 0.5, 0.5]
    returns = compute_frontier_discounted_returns(progress, success=0.0, beta=0.5, gamma=0.94)
    assert np.all(returns <= 1e-12), f"Expected non-positive returns on cyclic loop, got {returns}"
    # The drop turn itself must strictly incur negative return
    assert returns[1] < 0.0


def test_proposition_1_cumulative_positive_shaping_bounded_by_beta() -> None:
    """Cumulative positive frontier gain across any episode cannot exceed beta."""
    progress = [0.0, 0.4, 0.1, 0.4, 0.7, 0.2, 0.9, 0.3, 1.0]
    beta = 0.5
    frontier = np.maximum.accumulate(progress)
    pos_gains = np.sum(np.maximum(0.0, np.diff(frontier))) * beta
    assert pos_gains <= beta + 1e-12


def test_proposition_2_exact_binary_sharpness() -> None:
    """On pure binary tasks, G_t == (1 + beta) * gamma^{T - 1 - t} * z."""
    t_len = 12
    beta, gamma = 0.5, 0.94
    progress = [0.0] * t_len + [1.0]
    returns = compute_frontier_discounted_returns(progress, success=1.0, beta=beta, gamma=gamma)
    expected = np.array([(1.0 + beta) * (gamma ** (t_len - 1 - t)) for t in range(t_len)])
    np.testing.assert_allclose(returns, expected, rtol=1e-10, atol=1e-10)

    # Concise 12-turn win must have strictly higher trajectory-mean return than 48-turn win
    long_progress = [0.0] * 48 + [1.0]
    long_returns = compute_frontier_discounted_returns(long_progress, success=1.0, beta=beta, gamma=gamma)
    assert float(np.mean(returns)) > float(np.mean(long_returns))


def test_proposition_2_failed_rollout_prefix_preservation() -> None:
    """On a failed multi-stage rollout, pre-stall turns stay > 0 while post-stall turns == 0."""
    # Reaches 0.5 at turn 2, then stalls for 4 turns and fails (z=0)
    progress = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    returns = compute_frontier_discounted_returns(progress, success=0.0, beta=0.5, gamma=0.94)
    assert returns[0] > 0.0 and returns[1] > 0.0
    assert math.isclose(returns[1], 0.25, rel_tol=1e-9)
    assert math.isclose(returns[0], 0.25 * 0.94, rel_tol=1e-9)
    np.testing.assert_allclose(returns[2:], 0.0, atol=1e-12)


def test_tb_norm_equal_trajectory_weighting_and_batch_floor() -> None:
    """Long 60-turn failure must not outweigh fast 10-turn win by 6x in group mean."""
    fast_win = np.full(10, 1.0)
    long_fail = np.zeros(60)
    advs = compute_tb_norm_advantages([fast_win, long_fail], sigma_batch=None)
    # Exact 1/G mean is 0.5, sigma is 0.5 -> +1.0 for fast win, -1.0 for long fail
    np.testing.assert_allclose(advs[0], 1.0, atol=1e-6)
    np.testing.assert_allclose(advs[1], -1.0, atol=1e-6)

    # Batch floor prevents noise amplification when sigma_g << sigma_batch
    tiny_a = np.full(5, 0.01)
    tiny_b = np.full(5, 0.0)
    advs_floored = compute_tb_norm_advantages([tiny_a, tiny_b], sigma_batch=0.4, batch_floor_ratio=0.5)
    # denom = max(0.005, 0.2) = 0.2 -> max |adv| = 0.005 / 0.2 = 0.025 (not 1.0!)
    assert float(np.max(np.abs(advs_floored[0]))) == pytest.approx(0.025, rel=1e-5)


def test_fdpo_batch_advantages_retains_all_fail_partial_progress_group() -> None:
    """All-fail group with differing partial progress must retain non-zero learning signal."""
    eps = [
        RolloutEpisode("g1", (0.0, 0.5, 0.5, 0.5), success=0.0),
        RolloutEpisode("g1", (0.0, 0.0, 0.0, 0.0), success=0.0),
    ]
    assert group_has_learning_signal(eps)
    advs = compute_fdpo_batch_advantages(eps, FDPOConfig())
    assert float(np.mean(advs[0])) > 0.0
    assert float(np.mean(advs[1])) < 0.0


def test_scah_binary_cap_and_progress_stall() -> None:
    """Progress tasks early-stop after K=24 stalled turns; binary tasks auto-exempt & use Q90 cap."""
    cfg = SCAHConfig(stall_window_k=24, binary_min_samples=8, binary_min_cap=36)

    stalled = [0.0, 0.3] + [0.3] * 24
    assert should_stop_on_progress_stall(stalled, task_emits_progress=True, cfg=cfg) is True
    assert should_stop_on_progress_stall(stalled, task_emits_progress=False, cfg=cfg) is False

    # Binary quantile cap: <8 samples returns default_max_turns
    assert compute_adaptive_binary_cap([20, 22, 24], default_max_turns=120, cfg=cfg) == 120
    # 10 samples with Q90 ~ 30 -> ceil(1.5 * 30) = 45
    samples = [18, 20, 22, 24, 25, 26, 28, 29, 30, 31]
    cap = compute_adaptive_binary_cap(samples, default_max_turns=120, cfg=cfg)
    assert 44 <= cap <= 47

    tracker = AdaptiveHorizonTracker(default_max_turns=120, cfg=cfg)
    tracker.record_episode("stack_bowls", [0.0, 0.33, 0.66, 1.0], success=True)
    assert tracker.task_emits_progress("stack_bowls") is True
    assert tracker.should_terminate("stack_bowls", stalled) is True

    for t_len in samples:
        tracker.record_episode("binary_pick", [0.0] * t_len + [1.0], success=True)
    assert tracker.task_emits_progress("binary_pick") is False
    assert tracker.get_horizon_cap("binary_pick") == cap
