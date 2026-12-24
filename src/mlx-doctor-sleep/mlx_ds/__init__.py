"""MLX Doctor Sleep — Single-process Apple Silicon continual memory for frozen 4-bit MoE cores."""

from .adapters import (
    FrozenLoRATier,
    ParallelMemoryBlock,
    install_memory_blocks,
    run_sleep_sft,
    set_memory_mode,
    train_wake_step,
)
from .covariance import (
    DowndateResult,
    Float64CovarianceState,
    SpectralGauge,
    compute_or_load_key_covariance,
)
from .trace_store import LRUQueue, Rank1TraceStore

__all__ = [
    "DowndateResult",
    "Float64CovarianceState",
    "FrozenLoRATier",
    "LRUQueue",
    "ParallelMemoryBlock",
    "Rank1TraceStore",
    "SpectralGauge",
    "compute_or_load_key_covariance",
    "install_memory_blocks",
    "run_sleep_sft",
    "set_memory_mode",
    "train_wake_step",
]
