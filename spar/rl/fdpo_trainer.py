"""FDPO (Frontier-Discounted Policy Optimization) Ray Trainer & TaskRunner (SPAR Section 3.3).

Integrates:
  - Frontier-Gated Discounted Causal Return (F-DCA) + Trajectory-Balanced Normalization (TB-Norm)
  - Transient filesystem retry protection on distributed TransferQueue checkpoint snapshots
"""
from __future__ import annotations

import os
import shutil
import time
from typing import Any

import numpy as np
import ray
import transfer_queue as tq
from tensordict import TensorDict
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import apply_kl_penalty
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.workers.utils.padding import response_to_nested

from spar.rl.fdpo_advantages import compute_fdpo_advantages, compute_turn_discounted_returns, extract_turn_spans
from spar.rl_engine.trainer.runner import SparTaskRunner
from spar.rl_engine.trainer.trainer import SparRLTrainer

__all__ = [
    "FDPOTrainer",
    "FDPOTrainingRunner",
    "compute_fdpo_advantages",
    "compute_turn_discounted_returns",
    "extract_turn_spans",
]


class FDPOTrainer(SparRLTrainer):
    """Multi-turn async RL trainer overriding ``_compute_advantage`` with FDPO (F-DCA + TB-Norm)."""

    def _compute_advantage(self, batch: Any, metrics: dict) -> Any:
        fields = [
            "uid",
            "response_mask",
            "rm_scores",
            "rollout_log_probs",
            "old_log_probs",
            "ref_log_prob",
            "values",
            "extra_fields",
        ]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        extra_fields_list = data.pop("extra_fields").tolist()
        response_mask = data["response_mask"]

        dp = DataProto(batch=data.to_padded_tensor())
        dp.batch["token_level_scores"] = dp.batch["rm_scores"]
        dp.non_tensor_batch["uid"] = np.array(dp.batch.pop("uid").tolist(), dtype=object)

        if self.config.algorithm.use_kl_in_reward:
            dp, kl_metrics = apply_kl_penalty(
                dp, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
            )
            metrics.update(kl_metrics)
        else:
            dp.batch["token_level_rewards"] = dp.batch["token_level_scores"]

        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            rollout_corr_config is not None and "rollout_log_probs" in dp.batch and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            dp, is_metrics = compute_rollout_correction_and_add_to_batch(dp, rollout_corr_config)
            metrics.update(is_metrics)

        beta = float(os.environ.get("FDPO_BETA", "0.5"))
        gamma = float(os.environ.get("FDPO_GAMMA", "0.94"))
        eta = float(os.environ.get("FDPO_ETA", "1.0"))
        kappa = float(os.environ.get("FDPO_KAPPA", "0.5"))
        len_w_min = float(os.environ.get("FDPO_LEN_WEIGHT_MIN", "0.5"))
        len_w_max = float(os.environ.get("FDPO_LEN_WEIGHT_MAX", "2.0"))
        adv_clip = float(os.environ.get("FDPO_ADV_CLIP", "5.0"))

        advantages, returns, fdpo_metrics = compute_fdpo_advantages(
            token_level_rewards=dp.batch["token_level_rewards"],
            response_mask=dp.batch["response_mask"],
            uids=dp.non_tensor_batch["uid"],
            extra_fields_list=extra_fields_list,
            beta=beta,
            gamma=gamma,
            eta=eta,
            kappa=kappa,
            len_weight_min=len_w_min,
            len_weight_max=len_w_max,
            adv_clip=adv_clip,
        )
        dp.batch["advantages"] = advantages
        dp.batch["returns"] = returns
        metrics.update(fdpo_metrics)

        out_fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            out_fields.append("token_level_rewards")
        if rollout_correction:
            out_fields.append("response_mask")
            if "rollout_is_weights" in dp.batch:
                out_fields.append("rollout_is_weights")

        output = {field: response_to_nested(dp.batch[field], response_mask) for field in out_fields}
        output_td = TensorDict(output, batch_size=len(batch))
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output_td)

    def _save_checkpoint(self):
        """Retry-resilient checkpoint save for distributed shared-filesystem TransferQueue snapshots."""
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        try:
            return super()._save_checkpoint()
        except Exception as exc:
            actor_dir = os.path.join(local_global_step_folder, "actor")
            data_pt = os.path.join(local_global_step_folder, "data.pt")
            if not (os.path.isdir(actor_dir) and os.path.isfile(data_pt)):
                raise
            print(
                f"[FDPOTrainer] WARNING: TransferQueue snapshot failed after actor+data.pt saved ({exc}); retrying...",
                flush=True,
            )
            tq_dir = os.path.join(local_global_step_folder, "transfer_queue")
            shutil.rmtree(tq_dir, ignore_errors=True)
            time.sleep(3)
            try:
                if self.trainer_mode != "sync":
                    tq.save_checkpoint(tq_dir, metadata={"global_steps": self.global_steps})
            except Exception as exc2:
                print(
                    f"[FDPOTrainer] WARNING: TransferQueue retry failed ({exc2}); completing atomic actor checkpoint.",
                    flush=True,
                )
                shutil.rmtree(tq_dir, ignore_errors=True)
            latest_txt = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
            with open(latest_txt, "w") as f:
                f.write(str(self.global_steps))
            self.checkpoint_callback.on_save(
                trainer=self, global_step=self.global_steps, checkpoint_dir=local_global_step_folder, async_save=False
            )


@ray.remote
class FDPOTrainingRunner(SparTaskRunner):
    """Ray remote task runner launching ``FDPOTrainer``."""

    def build_trainer(self, config):
        return FDPOTrainer(config=config)
