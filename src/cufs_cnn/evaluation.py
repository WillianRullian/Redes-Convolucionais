"""Métricas de avaliação, calibração de threshold ótimo e serialização de resultados."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

from cufs_cnn.config import CLASS_NAMES


@dataclass
class EvaluationResult:
    """Resumo numérico de métricas de classificação binária."""

    roc_auc: float | None
    optimal_threshold: float
    threshold_source: str
    accuracy: float
    classification_report_dict: dict[str, Any]
    classification_report_text: str
    confusion_matrix: list[list[int]]
    fpr: list[float]
    tpr: list[float]
    thresholds: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Converte o resultado em dicionário serializável em JSON."""
        return {
            "roc_auc": self.roc_auc,
            "optimal_threshold": float(self.optimal_threshold),
            "threshold_source": self.threshold_source,
            "accuracy": float(self.accuracy),
            "classification_report": self.classification_report_dict,
            "confusion_matrix": self.confusion_matrix,
        }


def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    """Calcula o threshold ótimo pelo índice de Youden (maximiza ``TPR - FPR``)."""
    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_probs_arr = np.asarray(y_probs, dtype=float).ravel()

    if len(np.unique(y_true_arr)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_true_arr, y_probs_arr)
    finite_mask = np.isfinite(thresholds)
    if not np.any(finite_mask):
        return 0.5

    j_scores = tpr[finite_mask] - fpr[finite_mask]
    best_idx = int(np.argmax(j_scores))
    best_threshold = float(thresholds[finite_mask][best_idx])
    return float(np.clip(best_threshold, 0.0, 1.0))


def evaluate_predictions(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float | None = None,
    threshold_source: str = "validation",
) -> EvaluationResult:
    """Calcula ROC-AUC, matriz de confusão e relatório de classificação."""
    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_probs_arr = np.asarray(y_probs, dtype=float).ravel()

    if threshold is None:
        used_threshold = find_optimal_threshold(y_true_arr, y_probs_arr)
    else:
        used_threshold = float(threshold)

    y_pred = (y_probs_arr >= used_threshold).astype(int)

    has_both_classes = len(np.unique(y_true_arr)) >= 2
    if has_both_classes:
        roc_auc: float | None = float(roc_auc_score(y_true_arr, y_probs_arr))
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_probs_arr)
        fpr_list = [float(x) for x in fpr]
        tpr_list = [float(x) for x in tpr]
        thr_list = [float(x) if np.isfinite(x) else 1.0 for x in thresholds]
    else:
        roc_auc = None
        fpr_list, tpr_list, thr_list = [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]

    report_dict = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).tolist()
    accuracy = float(np.mean(y_true_arr == y_pred))

    return EvaluationResult(
        roc_auc=roc_auc,
        optimal_threshold=used_threshold,
        threshold_source=threshold_source,
        accuracy=accuracy,
        classification_report_dict=report_dict,
        classification_report_text=report_text,
        confusion_matrix=cm,
        fpr=fpr_list,
        tpr=tpr_list,
        thresholds=thr_list,
    )


def save_metrics(
    result: EvaluationResult,
    history_dict: dict[str, list[float]] | None,
    output_path: Path,
) -> Path:
    """Salva métricas de avaliação e histórico de treino em JSON."""
    payload: dict[str, Any] = result.to_dict()
    if history_dict is not None:
        payload["history"] = {
            k: [float(v) for v in values] for k, values in history_dict.items()
        }

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
