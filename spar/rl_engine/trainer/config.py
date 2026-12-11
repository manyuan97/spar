from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf

from spar.rl_engine.trainer.engine import PearFSDPEngine
from verl.workers.config import FSDPEngineConfig


@dataclass
class PearFSDPEngineConfig(FSDPEngineConfig):
    """verl's FSDP engine config with the keys of PEAR's engine: a model family's training kernels and whether they
    install a GPU generation's backend."""

    # a model family's training kernels, by class path (spar/rl_engine/models/kernels.py); None: verl's engine as it is
    kernels: str | None = None
    # whether the kernels install the backend of the machine's GPU generation, beside what they install on any GPU
    use_gpu_backend: bool = False
    # skip FP32 vision tower requirement and Bf16x3Linear patching (runs vision tower in native BF16 + FA2 for SFT)
    fast_vision_bf16: bool = False
    # CPT/SFT speedup: pass SP-aligned shift_loss_mask to fused forward so lm_head only projects supervised tokens
    # and skips entropy computation (100% mathematically equivalent for CE loss, skips ~80-90% of vocab GEMM)
    supervised_only_head: bool = False
    # Multi-doc packing: derive exact sub-document cu_seqlens from text position_ids == 0 so both full attention and
    # linear attention (GDN) strictly isolate every packed sub-document inside a single dataset item
    split_cu_seqlens_from_position_ids: bool = False
    # Optional vision-tower LR multiplier relative to optim.lr (e.g. 0.3 for CPT); None keeps single param group
    vit_lr_scale: float | None = None
    # Optional Warmup-Stable-Decay (WSD) final cosine decay fraction of total_training_steps (e.g. 0.15)
    wsd_decay_ratio: float | None = None
    # Selective activation checkpointing: disable checkpointing on the vision tower and/or the last N LLM decoder
    # layers (whose backward runs first, freeing their saved activations before any earlier layer recomputes)
    skip_vision_checkpointing: bool = False
    skip_ckpt_tail_layers: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.use_gpu_backend and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.use_gpu_backend requires actor.fsdp_config.kernels, whose GPU backend it is."
            )
        # verl only keeps FSDP2 from casting the layers' inputs back: the fp32 stream itself is a model family's
        if (self.mixed_precision or {}).get("fp32_residual") and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.mixed_precision.fp32_residual requires actor.fsdp_config.kernels, "
                "whose stream it is."
            )
        # importing this class registered PEAR's engine; another device or vendor key may still win the lookup
        if self.kernels:
            PearFSDPEngine.require_registered(self.strategy)


class RunConfig:
    """A run's composed config as an entry point hands it to verl's launch."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def prepare(self) -> None:
        """Sets what follows from the run's sizes and resolves the workers' environment."""
        self._set_sizes()

        # verl merges the workers' environment into its own outside this config, where a value that interpolates one of
        # the run's keys would stay its text
        OmegaConf.resolve(self.config.ray_kwargs)

    def _set_sizes(self) -> None:
        """Sets verl's keys that follow from run_sizes: a replica's decoding slots, the agent loop's processes and the
        sessions kept generating across all replicas."""
        sizes = self.config.run_sizes
        if sizes.sessions_per_replica is None:  # the run gave none: verl's keys stand as it composed them
            return

        rollout = self.config.actor_rollout_ref.rollout
        replica_n = rollout.nnodes * rollout.n_gpus_per_node // rollout.tensor_model_parallel_size

        rollout.max_num_seqs = sizes.seqs_per_session * sizes.sessions_per_replica
        rollout.agent.num_workers = replica_n * rollout.max_num_seqs // sizes.seqs_per_agent_worker
        self.config.trainer.v1.sampler.max_inflight_sessions = replica_n * sizes.sessions_per_replica


SparFSDPEngineConfig = PearFSDPEngineConfig
