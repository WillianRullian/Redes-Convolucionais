"""Pacote principal para classificação binária no dataset CUFS com CNN."""

from __future__ import annotations

from cufs_cnn.config import (
    CLASS_NAMES,
    DataConfig,
    ModelConfig,
    PipelineConfig,
    TrainConfig,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "CLASS_NAMES",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "PipelineConfig",
]
