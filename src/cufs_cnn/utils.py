"""Utilitários de logging, reprodutibilidade e manipulação de diretórios."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configura logging estruturado para o pacote ``cufs_cnn``."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("cufs_cnn")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(numeric_level)
    logger.propagate = False
    return logger


def set_global_seed(seed: int = 23) -> None:
    """Define seeds globais em Python, NumPy e TensorFlow (se disponível)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def ensure_dir(path: Path) -> Path:
    """Garante que o diretório exista e retorna seu objeto ``Path``."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target
