"""Testes para métricas de avaliação e persistência em cufs_cnn.evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cufs_cnn.evaluation import evaluate_predictions, find_optimal_threshold, save_metrics


def test_find_optimal_threshold_separable_scores() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.3, 0.75, 0.85, 0.95])
    threshold = find_optimal_threshold(y_true, y_probs)
    assert 0.3 < threshold <= 0.75


def test_evaluate_predictions_and_save_metrics(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([0.1, 0.35, 0.8, 0.9])
    res = evaluate_predictions(y_true, y_probs, threshold=0.5, threshold_source="validation")

    assert res.roc_auc == 1.0
    assert res.accuracy == 1.0
    assert res.confusion_matrix == [[2, 0], [0, 2]]
    assert res.threshold_source == "validation"

    metrics_file = save_metrics(
        res,
        {"loss": [0.7, 0.5], "val_loss": [0.68, 0.52]},
        tmp_path / "metrics.json",
    )
    payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert payload["roc_auc"] == 1.0
    assert payload["optimal_threshold"] == 0.5
    assert payload["history"]["loss"] == [0.7, 0.5]
