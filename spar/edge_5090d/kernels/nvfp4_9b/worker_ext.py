from __future__ import annotations

from typing import Any

from spar.edge_5090d.kernels.nvfp4_9b.extension import RtxBlackwellNvfp49BExtension
from spar.edge_5090d.kernels.nvfp4_9b.runner import DecodeLaunch


class Megakernel9BWorkerExtension:
    """vLLM worker_extension_cls that installs the Qwen3.5-9B SM120 persistent C++ Megakernel before model init."""

    def __new__(cls, **kwargs: Any) -> Megakernel9BWorkerExtension:
        instance = super().__new__(cls)
        vllm_config = kwargs["vllm_config"]
        if vllm_config.kernel_config.linear_backend == "auto":
            vllm_config.kernel_config.linear_backend = "flashinfer_cutlass"
        RtxBlackwellNvfp49BExtension.load()
        DecodeLaunch.install()
        return instance
