"""FDPO AgentLoop: Frontier-Gated Progress Tracking + Online Self-Calibrating Adaptive Horizon (SCAH).

Key properties:
  - Validation rollouts NEVER early-stop and ALWAYS return pure binary 0/1 success as ``reward_score``
    for apples-to-apples evaluation against binary RL baselines.
  - Training rollouts track official environment progress ``p_0..p_T`` and monotone frontier ``m_t = max_{s<=t} p_s``.
  - Group filter score passed to dynamic sampling is ``R_filter = z + beta * m_final``:
      * All-success groups (``z=1, m_final=1``) -> constant ``1 + beta`` -> ``std = 0`` -> skipped.
      * All-zero no-progress groups (``z=0, m_final=0``) -> constant ``0`` -> ``std = 0`` -> skipped.
      * All-zero partial-progress groups (``z=0, var(m_final) > 0``) -> retained to prevent 0% starvation.
      * Mixed success/failure groups -> retained.
  - Online Self-Calibrating Adaptive Horizon (SCAH, zero hard-coded task lists):
      * Auto-detects progress-emitting tasks on first observation of ``0 < p_t < 1`` -> early-stops
        after ``K`` consecutive turns without frontier gain.
      * Pure binary tasks never trigger stagnation stopping; once ``>= N_min`` successes are observed,
        stalled rollouts are capped at ``max(T_min, ceil(q_mult * Q_90(T_succ)))``.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState
from verl.utils.profiler import simple_timer

from spar.rl.ray_horizon_registry import (
    FDPOHorizonRegistry,
    compute_adaptive_binary_cap,
    get_registry_actor as _get_registry_actor,
)
from spar.rl_engine.agent_loop.agent_loop import SparAgentLoop
from spar.rl_engine.agent_loop.episode import EndReason
from spar.rl_engine.agent_loop.protocol import InvalidAction
from spar.rl_engine.utils.logging_utils import get_logger

logger = get_logger(__name__)

__all__ = ["FDPOAgentLoop", "FDPOHorizonRegistry", "compute_adaptive_binary_cap"]


def _extract_progress(result: dict[str, Any]) -> float:
    if result.get("done") and sum(float(r) for r in (result.get("rewards") or [])) > 0.0:
        return 1.0
    raw = result.get("process_score")
    if raw is None:
        return 0.0
    val = float(raw)
    if val > 1.0 + 1e-6:
        val = val / 100.0
    return max(0.0, min(1.0, val))


def _is_intermediate_progress(p: float) -> bool:
    return 1e-4 < p < 1.0 - 1e-4


_LOCAL_DENSE_TASKS: set[str] = set()
_LOCAL_SUCC_TURNS: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=200))


class FDPOAgentLoop(SparAgentLoop):
    """Multi-turn embodied agent loop extended with FDPO frontier progress tracking and SCAH."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fdpo_beta: float = float(os.environ.get("FDPO_BETA", "0.5"))
        self.fdpo_dense_stagnant_k: int = max(0, int(os.environ.get("FDPO_DENSE_STAGNANT_K", "24")))
        self.fdpo_binary_min_samples: int = max(1, int(os.environ.get("FDPO_BINARY_MIN_SAMPLES", "8")))
        self.fdpo_binary_min_cap: int = max(10, int(os.environ.get("FDPO_BINARY_MIN_CAP", "36")))
        self.fdpo_binary_q_mult: float = float(os.environ.get("FDPO_BINARY_Q_MULT", "1.5"))
        self.fdpo_enable_scah: bool = os.environ.get("FDPO_ENABLE_SCAH", "1") == "1"

        self._registry = (
            _get_registry_actor(self.fdpo_binary_min_samples, self.fdpo_binary_min_cap, self.fdpo_binary_q_mult)
            if self.fdpo_enable_scah
            else None
        )

        self._fdpo_is_validate: bool = False
        self._fdpo_task_name: str = ""
        self._fdpo_progress: list[float] = []
        self._fdpo_frontier: float = 0.0
        self._fdpo_stagnant_turns: int = 0
        self._fdpo_saw_dense: bool = False
        self._fdpo_task_is_dense: bool = False
        self._fdpo_binary_cap: int = 0
        self._fdpo_early_stop_mode: str = "none"

    def _reset_fdpo_state(self) -> None:
        self._fdpo_task_name = ""
        self._fdpo_progress = []
        self._fdpo_frontier = 0.0
        self._fdpo_stagnant_turns = 0
        self._fdpo_saw_dense = False
        self._fdpo_task_is_dense = False
        self._fdpo_binary_cap = 0
        self._fdpo_early_stop_mode = "none"

    def _resolve_task_name(self) -> str:
        env_args = getattr(self.episode, "env_args", None) or {}
        if isinstance(env_args, dict):
            tn = env_args.get("task_name") or env_args.get("task")
            if tn:
                return str(tn)
            if env_args.get("suite") is not None:
                return f"{env_args.get('suite')}_t{env_args.get('task_id', '')}"
        return ""

    async def _query_task_horizon(self, task_name: str) -> tuple[bool, int]:
        if not self.fdpo_enable_scah or not task_name:
            return False, 0
        if self._registry is not None:
            try:
                is_dense, cap = await self._registry.get_policy.remote(task_name)
                if is_dense:
                    _LOCAL_DENSE_TASKS.add(task_name)
                return bool(is_dense), int(cap)
            except Exception:
                pass
        if task_name in _LOCAL_DENSE_TASKS:
            return True, 0
        cap = compute_adaptive_binary_cap(
            list(_LOCAL_SUCC_TURNS.get(task_name, ())),
            min_samples=self.fdpo_binary_min_samples,
            min_cap=self.fdpo_binary_min_cap,
            q_mult=self.fdpo_binary_q_mult,
        )
        return False, cap

    def _report_task_episode(self, task_name: str, saw_dense: bool, success: bool, num_turns: int) -> None:
        if not self.fdpo_enable_scah or not task_name:
            return
        if saw_dense:
            _LOCAL_DENSE_TASKS.add(task_name)
        if success and num_turns > 0:
            _LOCAL_SUCC_TURNS[task_name].append(int(num_turns))
        if self._registry is not None:
            try:
                self._registry.record_episode.remote(task_name, bool(saw_dense), bool(success), int(num_turns))
            except Exception:
                pass

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        self._reset_fdpo_state()
        if agent_data.messages:
            raise ValueError(
                f"the dataset row carries a prompt; EpisodeDataset rows must not: {agent_data.messages[:1]}"
            )
        self._fdpo_task_name = self._resolve_task_name()
        if not self._fdpo_is_validate:
            self._fdpo_task_is_dense, self._fdpo_binary_cap = await self._query_task_horizon(self._fdpo_task_name)

        content, result = await self.tool.open(self.episode)
        p0 = _extract_progress(result)
        self._fdpo_progress = [p0]
        self._fdpo_frontier = p0
        if _is_intermediate_progress(p0):
            self._fdpo_saw_dense = True
            self._fdpo_task_is_dense = True
            self._fdpo_binary_cap = 0

        agent_data.image_data = []
        self._add_messages(
            agent_data,
            {"role": "system", "content": self.tool.system_prompt(result)},
            {"role": "user", "content": content},
        )
        state = await super(SparAgentLoop, self)._handle_pending_state(agent_data, sampling_params)
        prompt = await self.loop.run_in_executor(None, self.tokenizer.decode, agent_data.prompt_ids)
        if any(name in prompt for name in self.tools):
            raise RuntimeError(f"the prompt renders a tool schema ({sorted(self.tools)}): no prompt may carry one")
        return state

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        with simple_timer("tool_calls", agent_data.metrics):
            action = json.loads(agent_data.tool_calls[0].arguments)
            try:
                content, result = await self.tool.step(self.episode, action)
            except InvalidAction as exc:
                logger.warning("PARSE_FAILURE env=%s error=%r", self.episode.env_args, str(exc))
                self.end_reason = EndReason.PARSE
                return AgentState.TERMINATED

        self.episode.update(result)
        self._update_adaptive_triggers(action)

        pt = _extract_progress(result)
        self._fdpo_progress.append(pt)
        if _is_intermediate_progress(pt):
            self._fdpo_saw_dense = True
            if not self._fdpo_task_is_dense:
                self._fdpo_task_is_dense = True
                self._fdpo_binary_cap = 0
                if self._fdpo_task_name:
                    _LOCAL_DENSE_TASKS.add(self._fdpo_task_name)
                    if self._registry is not None:
                        try:
                            self._registry.mark_dense.remote(self._fdpo_task_name)
                        except Exception:
                            pass

        if pt > self._fdpo_frontier + 1e-6:
            self._fdpo_frontier = pt
            self._fdpo_stagnant_turns = 0
        else:
            self._fdpo_stagnant_turns += 1

        if self.episode.done:
            self.end_reason = EndReason.ENV
            return AgentState.TERMINATED

        if not self._fdpo_is_validate and self.fdpo_enable_scah:
            num_turns_so_far = len(self._fdpo_progress) - 1
            if self._fdpo_task_is_dense:
                if self.fdpo_dense_stagnant_k > 0 and self._fdpo_stagnant_turns >= self.fdpo_dense_stagnant_k:
                    self._fdpo_early_stop_mode = "dense_stagnant"
                    self.end_reason = EndReason.BUDGET
                    return AgentState.TERMINATED
            else:
                if self._fdpo_binary_cap > 0 and num_turns_so_far >= self._fdpo_binary_cap:
                    self._fdpo_early_stop_mode = "binary_cap"
                    self.end_reason = EndReason.BUDGET
                    return AgentState.TERMINATED

        return await self._resume_generating(agent_data, {"role": "user", "content": content})

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        temp = float(sampling_params.get("temperature", 1.0))
        self._fdpo_is_validate = bool(kwargs.get("validate", False)) or (temp < 0.99)
        self._reset_fdpo_state()

        output = await super().run(sampling_params, **kwargs)

        z = 1.0 if self.episode.success else 0.0
        prog = list(self._fdpo_progress) if self._fdpo_progress else [0.0]
        if z > 0.5:
            prog[-1] = 1.0
        num_turns = max(len(prog) - 1, 0)
        p_final = 1.0 if z > 0.5 else float(prog[-1])
        m_final = 1.0 if z > 0.5 else float(max(prog))

        if not self._fdpo_is_validate:
            self._report_task_episode(
                self._fdpo_task_name,
                saw_dense=self._fdpo_saw_dense,
                success=(z > 0.5),
                num_turns=num_turns,
            )

        if self._fdpo_is_validate:
            output.reward_score = z
        else:
            output.reward_score = float(z + self.fdpo_beta * m_final)

        output.extra_fields["fdpo_turn_progress"] = prog
        output.extra_fields["fdpo_meta"] = {
            "task_name": self._fdpo_task_name,
            "success": z,
            "p_final": p_final,
            "frontier": m_final,
            "num_turns": num_turns,
            "task_is_dense": bool(self._fdpo_task_is_dense),
            "binary_cap": int(self._fdpo_binary_cap),
            "early_stop_mode": self._fdpo_early_stop_mode,
            "is_validate": self._fdpo_is_validate,
            "filter_score": float(output.reward_score),
        }
        return output
