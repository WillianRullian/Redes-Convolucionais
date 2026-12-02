"""Testes para configurações e serialização JSON em cufs_cnn.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from cufs_cnn.config import DataConfig, ModelConfig, PipelineConfig, TrainConfig


def test_default_pipeline_config() -> None:
    cfg = PipelineConfig()
    assert cfg.data.image_size == (250, 200)
    assert cfg.data.input_shape == (250, 200, 3)
    assert cfg.model.conv_filters == (32, 64, 128)
    assert cfg.train.epochs == 20


def test_invalid_split_ratios_raise() -> None:
    with pytest.raises(ValueError, match="soma"):
        DataConfig(train_ratio=0.5, val_ratio=0.3, test_ratio=0.3)

    with pytest.raises(ValueError, match="train_ratio"):
        DataConfig(train_ratio=0.0, val_ratio=0.5, test_ratio=0.5)


def test_invalid_model_and_train_config_raise() -> None:
    with pytest.raises(ValueError, match="dropout_rate"):
        ModelConfig(dropout_rate=1.0)

    with pytest.raises(ValueError, match="learning_rate"):
        ModelConfig(learning_rate=0.0)

    with pytest.raises(ValueError, match="epochs"):
        TrainConfig(epochs=0)


def test_pipeline_config_json_roundtrip(tmp_path: Path) -> None:
    original = PipelineConfig(
        data=DataConfig(image_height=120, image_width=100, oversample_train=False, random_state=7),
        model=ModelConfig(dropout_rate=0.3, l2_reg=1e-4, use_augmentation=True),
        train=TrainConfig(epochs=5, batch_size=16, output_dir=tmp_path / "out"),
    )
    saved = original.save_json(tmp_path / "config.json")
    loaded = PipelineConfig.from_json(saved)

    assert loaded.data.image_size == (120, 100)
    assert loaded.data.oversample_train is False
    assert loaded.model.dropout_rate == 0.3
    assert loaded.model.use_augmentation is True
    assert loaded.train.epochs == 5
    assert loaded.train.output_dir == tmp_path / "out"
