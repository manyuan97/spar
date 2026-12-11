"""Token-level PyTorch implementation of FDPO advantage computation (SPAR Section 3.3 & Appendix A).

Implements:
  - Frontier-Gated Discounted Causal Return (Eq. 2) mapped onto contiguous assistant turn spans.
  - Trajectory-Balanced, Batch-Floored Normalization (TB-Norm, Eq. 3) with optional soft length
    equalization and telemetry metrics for on-policy RL training.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch


def extract_turn_spans(mask_1d: torch.Tensor) -> list[tuple[int, int]]:
    """Return list of ``(start, end)`` half-open index spans for contiguous runs of ``response_mask > 0``."""
    m = (mask_1d > 0).to(torch.int8).cpu().tolist()
    spans: list[tuple[int, int]] = []
    n = len(m)
    i = 0
    while i < n:
        if m[i]:
            j = i + 1
            while j < n and m[j]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def compute_turn_discounted_returns(
    progress: list[float],
    num_turns: int,
    success: float,
    beta: float = 0.5,
    gamma: float = 0.94,
    eta: float = 1.0,
) -> list[float]:
    """Compute FDPO frontier-gated discounted causal returns ``G_{i,t}`` for ``t = 0..num_turns-1``.

    With monotone frontier ``m_t = max_{s <= t} p_s``, novel progress ``delta^+ = m_{t+1} - m_t >= 0``
    is rewarded at most once per progress level while regressions ``delta^- = min(0, p_{t+1} - p_t) <= 0``
    are penalized immediately. Any drop-and-recover cycle yields non-positive net return even under ``gamma < 1``.
    """
    if num_turns <= 0:
        return []

    prog = [float(x) for x in progress] if progress else [0.0]
    t_exec = max(len(prog) - 1, 0)
    turn_r = [0.0] * num_turns

    m_cur = prog[0]
    for t in range(min(num_turns, t_exec)):
        p_prev = prog[t]
        p_next = prog[t + 1]
        m_next = max(m_cur, p_next)
        delta_frontier = m_next - m_cur
        delta_regress = min(0.0, p_next - p_prev)
        turn_r[t] = beta * (delta_frontier + eta * delta_regress)
        m_cur = m_next

    if success > 0.5:
        term_idx = min(t_exec - 1, num_turns - 1) if t_exec > 0 else num_turns - 1
        turn_r[term_idx] += float(success)

    g_list = [0.0] * num_turns
    running = 0.0
    for t in range(num_turns - 1, -1, -1):
        running = turn_r[t] + gamma * running
        g_list[t] = running
    return g_list


def compute_fdpo_advantages(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    uids: np.ndarray,
    extra_fields_list: list[Any],
    beta: float = 0.5,
    gamma: float = 0.94,
    eta: float = 1.0,
    kappa: float = 0.5,
    eps: float = 1e-3,
    len_weight_min: float = 0.5,
    len_weight_max: float = 2.0,
    adv_clip: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute token-level FDPO Frontier-Discounted, Trajectory-Balanced Turn Advantages.

    Args:
        token_level_rewards: ``(B, L)`` tensor whose row sum is the filter score / binary fallback.
        response_mask: ``(B, L)`` binary mask (1 on generated assistant tokens, 0 on observation/pad).
        uids: ``(B,)`` prompt group IDs.
        extra_fields_list: length-``B`` list of trajectory ``extra_fields`` dicts carrying
            ``fdpo_turn_progress`` and ``fdpo_meta``.

    Returns:
        ``(advantages, returns, fdpo_metrics)`` where ``advantages`` and ``returns`` are ``(B, L)``
        ``float32`` tensors masked by ``response_mask``.
    """
    device = token_level_rewards.device
    bsz, seq_len = response_mask.shape
    advantages = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)

    traj_scores = token_level_rewards.sum(dim=-1).detach().cpu().numpy().astype(np.float64)

    unwrapped: list[dict[str, Any]] = []
    for item in extra_fields_list:
        val = getattr(item, "data", item)
        unwrapped.append(val if isinstance(val, dict) else {})

    spans_by_i: dict[int, list[tuple[int, int]]] = {}
    returns_by_i: dict[int, list[float]] = {}
    mean_g_by_i: dict[int, float] = {}

    all_success: list[float] = []
    all_frontier: list[float] = []
    all_num_turns: list[float] = []
    all_es_dense: list[float] = []
    all_es_binary: list[float] = []
    all_dense_flag: list[float] = []
    all_g_means: list[float] = []

    for i in range(bsz):
        ef = unwrapped[i]
        meta = ef.get("fdpo_meta") or {}
        prog = ef.get("fdpo_turn_progress") or []
        z_i = float(meta.get("success", 1.0 if traj_scores[i] >= 1.0 - 1e-6 else 0.0))
        m_final = float(meta.get("frontier", max(prog) if prog else z_i))
        es_mode = str(meta.get("early_stop_mode", "none"))
        is_dense = float(bool(meta.get("task_is_dense", False)))

        spans = extract_turn_spans(response_mask[i])
        spans_by_i[i] = spans
        m = len(spans)
        g_list = compute_turn_discounted_returns(
            progress=prog,
            num_turns=m,
            success=z_i,
            beta=beta,
            gamma=gamma,
            eta=eta,
        )
        returns_by_i[i] = g_list
        if m > 0:
            mg = float(np.mean(g_list))
            mean_g_by_i[i] = mg
            all_g_means.append(mg)

        all_success.append(z_i)
        all_frontier.append(m_final)
        all_num_turns.append(float(meta.get("num_turns", m)))
        all_es_dense.append(1.0 if es_mode == "dense_stagnant" else 0.0)
        all_es_binary.append(1.0 if es_mode == "binary_cap" else 0.0)
        all_dense_flag.append(is_dense)

    valid_idxs = [i for i in range(bsz) if len(returns_by_i[i]) > 0]
    if valid_idxs:
        mu_batch = float(np.mean([mean_g_by_i[i] for i in valid_idxs]))
        var_batch = float(
            np.mean(
                [
                    float(np.mean([(g - mu_batch) ** 2 for g in returns_by_i[i]]))
                    for i in valid_idxs
                ]
            )
        )
        sigma_batch = float(np.sqrt(max(var_batch, 0.0)))
    else:
        sigma_batch = 0.0

    groups: dict[Any, list[int]] = defaultdict(list)
    for i in range(bsz):
        groups[uids[i]].append(i)

    all_advs: list[float] = []
    floor_hits = 0
    total_groups = 0
    fail_with_progress_turns = 0
    fail_with_progress_pos_turns = 0

    for _uid, idxs in groups.items():
        g_valid = [i for i in idxs if len(returns_by_i[i]) > 0]
        if len(g_valid) <= 1:
            continue
        total_groups += 1

        mu_g = float(np.mean([mean_g_by_i[i] for i in g_valid]))
        var_g = float(
            np.mean(
                [
                    float(np.mean([(g - mu_g) ** 2 for g in returns_by_i[i]]))
                    for i in g_valid
                ]
            )
        )
        sigma_g = float(np.sqrt(max(var_g, 0.0)))

        floor_val = kappa * sigma_batch
        if sigma_g < floor_val:
            floor_hits += 1
        denom = max(sigma_g, floor_val, eps)

        t_bar = float(np.mean([len(returns_by_i[i]) for i in g_valid]))

        for i in g_valid:
            spans = spans_by_i[i]
            g_list = returns_by_i[i]
            t_i = len(g_list)
            if len_weight_max > len_weight_min:
                w_i = float(np.clip(t_bar / float(t_i), len_weight_min, len_weight_max))
            else:
                w_i = 1.0

            z_i = all_success[i]
            m_i = all_frontier[i]
            for (s, e), g_val in zip(spans, g_list, strict=True):
                a_val = w_i * ((g_val - mu_g) / denom)
                if adv_clip > 0.0:
                    a_val = float(np.clip(a_val, -adv_clip, adv_clip))
                advantages[i, s:e] = a_val
                all_advs.append(a_val)

                if z_i < 0.5 and m_i > 1e-4 and g_val > 1e-6:
                    fail_with_progress_turns += 1
                    if a_val > 0.0:
                        fail_with_progress_pos_turns += 1

    advantages = advantages * response_mask.to(advantages.dtype)
    returns = advantages.clone()

    fdpo_metrics = {
        "fdpo/binary_success_mean": float(np.mean(all_success)) if all_success else 0.0,
        "fdpo/frontier_mean": float(np.mean(all_frontier)) if all_frontier else 0.0,
        "fdpo/discounted_return_mean": float(np.mean(all_g_means)) if all_g_means else 0.0,
        "fdpo/sigma_batch": sigma_batch,
        "fdpo/floor_active_ratio": (float(floor_hits) / float(total_groups)) if total_groups > 0 else 0.0,
        "fdpo/early_stop_dense_ratio": float(np.mean(all_es_dense)) if all_es_dense else 0.0,
        "fdpo/early_stop_binary_cap_ratio": float(np.mean(all_es_binary)) if all_es_binary else 0.0,
        "fdpo/dense_task_ratio": float(np.mean(all_dense_flag)) if all_dense_flag else 0.0,
        "fdpo/avg_turns": float(np.mean(all_num_turns)) if all_num_turns else 0.0,
        "fdpo/adv_std": float(np.std(all_advs)) if all_advs else 0.0,
        "fdpo/prefix_positive_fail_ratio": (
            float(fail_with_progress_pos_turns) / float(fail_with_progress_turns)
            if fail_with_progress_turns > 0
            else 0.0
        ),
    }
    return advantages, returns, fdpo_metrics
