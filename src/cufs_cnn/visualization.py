"""Funções de visualização compatíveis com modo headless (CLI/CI/VM) e Jupyter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay

from cufs_cnn.config import CLASS_NAMES
from cufs_cnn.evaluation import EvaluationResult


def _configure_backend(show: bool) -> Any:
    """Seleciona backend ``Agg`` em execução headless para evitar falhas sem display."""
    current = matplotlib.get_backend().lower()
    if not show and "inline" not in current and current != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if (
        not show
        and "inline" not in plt.get_backend().lower()
        and plt.get_backend().lower() != "agg"
    ):
        plt.switch_backend("Agg")

    return plt


def _finalize_figure(plt: Any, fig: Any, save_path: Path | None, show: bool) -> None:
    """Salva figura em disco quando solicitado e libera memória quando ``show=False``."""
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_class_distribution(
    df: pd.DataFrame,
    title: str = "Distribuição dos Rótulos",
    save_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plota a contagem de amostras por classe."""
    plt = _configure_backend(show)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        data=df,
        x="label",
        hue="label",
        palette="coolwarm",
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(CLASS_NAMES))
    ax.set_xlabel("Rótulo")
    ax.set_ylabel("Quantidade")
    fig.tight_layout()
    _finalize_figure(plt, fig, save_path, show)
    return save_path


def plot_sample_grid(
    df: pd.DataFrame,
    photos_dir: Path,
    num_images: int = 9,
    target_size: tuple[int, int] = (250, 200),
    save_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Exibe uma grade com amostras do dataset e seus respectivos rótulos."""
    plt = _configure_backend(show)
    count = min(num_images, len(df))
    cols = 3
    rows = max(1, int(np.ceil(count / cols)))
    height, width = target_size

    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < count:
            row = df.iloc[idx]
            img_path = Path(photos_dir) / str(row["filename"])
            with Image.open(img_path) as img:
                resized = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
                ax.imshow(resized)
            label_idx = int(row["label"])
            ax.set_title(f"Rótulo: {CLASS_NAMES[label_idx]}")
        ax.axis("off")

    fig.tight_layout()
    _finalize_figure(plt, fig, save_path, show)
    return save_path


def plot_training_history(
    history_dict: dict[str, list[float]],
    save_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plota curvas de perda e acurácia de treino e validação ao longo das épocas."""
    plt = _configure_backend(show)
    sns.set_theme(style="whitegrid")

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))

    if "loss" in history_dict:
        ax_loss.plot(history_dict["loss"], label="Treinamento", color="tab:blue")
    if "val_loss" in history_dict:
        ax_loss.plot(history_dict["val_loss"], label="Validação", color="tab:orange")
    ax_loss.set_title("Perda durante o Treinamento")
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Perda")
    ax_loss.legend()

    if "accuracy" in history_dict:
        ax_acc.plot(history_dict["accuracy"], label="Treinamento", color="tab:blue")
    if "val_accuracy" in history_dict:
        ax_acc.plot(history_dict["val_accuracy"], label="Validação", color="tab:orange")
    ax_acc.set_title("Acurácia durante o Treinamento")
    ax_acc.set_xlabel("Época")
    ax_acc.set_ylabel("Acurácia")
    ax_acc.legend()

    fig.tight_layout()
    _finalize_figure(plt, fig, save_path, show)
    return save_path


def plot_roc_curve(
    result: EvaluationResult,
    save_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plota a curva ROC com o valor de AUC."""
    plt = _configure_backend(show)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(6, 5))
    auc_label = f"AUC = {result.roc_auc:.3f}" if result.roc_auc is not None else "AUC = N/A"
    ax.plot(result.fpr, result.tpr, color="tab:blue", label=auc_label)
    ax.plot([0, 1], [0, 1], color="tab:red", linestyle="--", label="Aleatório")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
    ax.set_title("Curva ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _finalize_figure(plt, fig, save_path, show)
    return save_path


def plot_confusion_matrix(
    result: EvaluationResult,
    save_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plota a matriz de confusão a partir do resultado de avaliação."""
    plt = _configure_backend(show)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(result.confusion_matrix),
        display_labels=list(CLASS_NAMES),
    )
    disp.plot(cmap="Blues", colorbar=True, ax=ax)
    ax.set_title(f"Matriz de Confusão (threshold={result.optimal_threshold:.2f})")
    fig.tight_layout()
    _finalize_figure(plt, fig, save_path, show)
    return save_path
