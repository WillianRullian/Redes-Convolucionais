"""Definição, treinamento e persistência da Rede Neural Convolucional (Keras/TensorFlow)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cufs_cnn.config import ModelConfig, TrainConfig


def build_cnn_model(
    input_shape: tuple[int, int, int] = (250, 200, 3),
    config: ModelConfig | None = None,
) -> Any:
    """Constrói e compila a CNN binária preservando a arquitetura base do projeto."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers, regularizers

    cfg = config or ModelConfig()
    regularizer = regularizers.l2(cfg.l2_reg) if cfg.l2_reg > 0.0 else None

    layer_stack: list[Any] = [layers.Input(shape=input_shape)]

    if cfg.use_augmentation:
        layer_stack.extend(
            [
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.05),
                layers.RandomZoom(0.05),
            ]
        )

    for filters in cfg.conv_filters:
        layer_stack.extend(
            [
                layers.Conv2D(
                    filters,
                    cfg.kernel_size,
                    activation="relu",
                    kernel_regularizer=regularizer,
                ),
                layers.MaxPooling2D((2, 2)),
            ]
        )

    layer_stack.extend(
        [
            layers.GlobalAveragePooling2D(),
            layers.Dense(cfg.dense_units, activation="relu", kernel_regularizer=regularizer),
            layers.Dropout(cfg.dropout_rate),
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    model = models.Sequential(layer_stack, name="cufs_cnn")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    _ = tf.__version__
    return model


def train_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig | None = None,
    verbose: int = 1,
) -> Any:
    """Treina o modelo CNN com EarlyStopping monitorando ``val_loss``."""
    from tensorflow.keras.callbacks import EarlyStopping

    cfg = config or TrainConfig()
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=cfg.early_stopping_patience,
        restore_best_weights=True,
    )
    return model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=[early_stop],
        verbose=verbose,
    )


def save_model(model: Any, path: Path) -> Path:
    """Salva o modelo treinado em formato ``.keras``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save(target)
    return target


def load_model(path: Path) -> Any:
    """Carrega um modelo Keras salvo previamente."""
    import tensorflow as tf

    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Arquivo de modelo não encontrado: {model_path}")
    return tf.keras.models.load_model(model_path)
