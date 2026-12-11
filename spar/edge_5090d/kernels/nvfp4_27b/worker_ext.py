from __future__ import annotations

from typing import Any

from spar.edge_5090d.kernels.nvfp4_27b.extension import RtxBlackwellNvfp4Extension
from spar.edge_5090d.kernels.nvfp4_27b.runner import DecodeLaunch


class Megakernel27BWorkerExtension:
    """vLLM worker_extension_cls that installs the Qwen3.8-27B SM120 persistent C++ Megakernel before model init."""

    def __new__(cls, **kwargs: Any) -> Megakernel27BWorkerExtension:
        instance = super().__new__(cls)
        vllm_config = kwargs["vllm_config"]
        if vllm_config.kernel_config.linear_backend == "auto":
            vllm_config.kernel_config.linear_backend = "flashinfer_cutlass"
        RtxBlackwellNvfp4Extension.load()
        DecodeLaunch.install()
        return instance
