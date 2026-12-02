"""Testes da arquitetura CNN, contagem de parâmetros e persistência Keras."""

from __future__ import annotations

from pathlib import Path

from cufs_cnn.config import DataConfig, ModelConfig, TrainConfig
from cufs_cnn.data import prepare_datasets
from cufs_cnn.model import build_cnn_model, load_model, save_model, train_model


def test_default_model_architecture_and_params() -> None:
    model = build_cnn_model(input_shape=(250, 200, 3), config=ModelConfig())
    assert model.output_shape == (None, 1)
    assert model.count_params() == 101_569


def test_model_variants_augmentation_and_l2() -> None:
    cfg = ModelConfig(use_augmentation=True, l2_reg=1e-4, dropout_rate=0.3)
    model = build_cnn_model(input_shape=(64, 48, 3), config=cfg)
    assert model.output_shape == (None, 1)


def test_train_save_and_load_roundtrip(
    synthetic_cufs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    photos_dir, labels_path = synthetic_cufs
    splits = prepare_datasets(
        DataConfig(
            photos_dir=photos_dir,
            labels_path=labels_path,
            image_height=64,
            image_width=48,
            random_state=23,
        )
    )
    model = build_cnn_model(input_shape=(64, 48, 3), config=ModelConfig())
    history = train_model(
        model,
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        config=TrainConfig(epochs=1, batch_size=8),
        verbose=0,
    )
    assert "loss" in history.history

    saved_path = save_model(model, tmp_path / "model.keras")
    reloaded = load_model(saved_path)
    preds = reloaded.predict(splits.X_test[:2], verbose=0)
    assert preds.shape == (2, 1)
