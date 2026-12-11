"""Single-GPU RTX 5090D (SM120) edge quantization, megakernel runtime, and fast action engine."""

from .compaction import AnchoredVisualHistory, VisualTurnRecord
from .fast_action_engine import (
    MEGAKERNEL_9B_WORKER_EXT,
    MEGAKERNEL_27B_WORKER_EXT,
    SELECTIVE_FP8_TARGETS,
    Rtx5090DFastActionEngine,
)

__all__ = [
    "AnchoredVisualHistory",
    "MEGAKERNEL_9B_WORKER_EXT",
    "MEGAKERNEL_27B_WORKER_EXT",
    "Rtx5090DFastActionEngine",
    "SELECTIVE_FP8_TARGETS",
    "VisualTurnRecord",
]
