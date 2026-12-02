"""Fixtures compartilhadas para os testes do pacote cufs_cnn."""

from __future__ import annotations

from pathlib import Path

import pytest

from cufs_cnn.data import create_synthetic_dataset


@pytest.fixture()
def synthetic_cufs(tmp_path: Path) -> tuple[Path, Path]:
    """Cria um dataset sintético compacto e determinístico para testes rápidos."""
    return create_synthetic_dataset(
        output_dir=tmp_path / "cufs_synth",
        n_male=24,
        n_female=12,
        image_size=(64, 48),
        seed=23,
    )
