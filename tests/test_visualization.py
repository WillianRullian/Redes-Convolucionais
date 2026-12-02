"""Testes headless para geração de gráficos em cufs_cnn.visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cufs_cnn.evaluation import evaluate_predictions
from cufs_cnn.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_sample_grid,
    plot_training_history,
)


def test_all_plots_save_png_headless(
    synthetic_cufs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    photos_dir, labels_path = synthetic_cufs
    df = pd.read_csv(labels_path)

    dist_png = tmp_path / "dist.png"
    grid_png = tmp_path / "grid.png"
    hist_png = tmp_path / "hist.png"
    roc_png = tmp_path / "roc.png"
    cm_png = tmp_path / "cm.png"

    plot_class_distribution(df, save_path=dist_png, show=False)
    plot_sample_grid(
        df,
        photos_dir,
        num_images=6,
        target_size=(64, 48),
        save_path=grid_png,
        show=False,
    )
    plot_training_history(
        {
            "loss": [0.7, 0.6],
            "val_loss": [0.69, 0.58],
            "accuracy": [0.5, 0.7],
            "val_accuracy": [0.55, 0.72],
        },
        save_path=hist_png,
        show=False,
    )
    res = evaluate_predictions(
        np.array([0, 0, 1, 1]),
        np.array([0.2, 0.4, 0.7, 0.9]),
        threshold=0.5,
    )
    plot_roc_curve(res, save_path=roc_png, show=False)
    plot_confusion_matrix(res, save_path=cm_png, show=False)

    for artifact in (dist_png, grid_png, hist_png, roc_png, cm_png):
        assert artifact.exists()
        assert artifact.stat().st_size > 0
