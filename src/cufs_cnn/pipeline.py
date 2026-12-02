"""Orquestração ponta a ponta dos pipelines de treino, avaliação e inferência."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from cufs_cnn.config import CLASS_NAMES, PipelineConfig
from cufs_cnn.data import (
    create_synthetic_dataset,
    prepare_datasets,
    preprocess_image,
)
from cufs_cnn.evaluation import (
    EvaluationResult,
    evaluate_predictions,
    find_optimal_threshold,
    save_metrics,
)
from cufs_cnn.model import build_cnn_model, load_model, save_model, train_model
from cufs_cnn.utils import ensure_dir, set_global_seed
from cufs_cnn.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_history,
)

logger = logging.getLogger("cufs_cnn.pipeline")


def run_training_pipeline(
    config: PipelineConfig,
    use_synthetic: bool = False,
    save_plots: bool = True,
    show_plots: bool = False,
) -> dict[str, Any]:
    """Executa preparação, treino, calibração em validação, avaliação em teste e artefatos."""
    set_global_seed(config.data.random_state)
    output_dir = ensure_dir(config.train.output_dir)

    if use_synthetic:
        synth_dir = output_dir / "synthetic_data"
        photos_dir, labels_path = create_synthetic_dataset(
            output_dir=synth_dir,
            image_size=config.data.image_size,
            seed=config.data.random_state,
        )
        config.data.photos_dir = photos_dir
        config.data.labels_path = labels_path
        logger.info("Usando dataset sintético em %s.", synth_dir)

    splits = prepare_datasets(config.data)
    logger.info(
        "Dataset preparado | treino=%d | validação=%d | teste=%d",
        len(splits.X_train),
        len(splits.X_val),
        len(splits.X_test),
    )

    model = build_cnn_model(input_shape=config.data.input_shape, config=config.model)
    history = train_model(
        model,
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        config=config.train,
    )

    val_probs = model.predict(splits.X_val, verbose=0).ravel()
    optimal_threshold = find_optimal_threshold(splits.y_val, val_probs)

    test_probs = model.predict(splits.X_test, verbose=0).ravel()
    eval_result = evaluate_predictions(
        splits.y_test,
        test_probs,
        threshold=optimal_threshold,
        threshold_source="validation",
    )

    model_path = save_model(model, output_dir / "model.keras")
    config_path = config.save_json(output_dir / "config.json")
    metrics_path = save_metrics(eval_result, history.history, output_dir / "metrics.json")

    plots_dir = ensure_dir(output_dir / "plots")
    saved_plots: dict[str, str] = {}
    if save_plots or show_plots:
        plot_specs = [
            (
                "class_distribution_raw",
                plot_class_distribution(
                    splits.raw_df,
                    title="Distribuição Inicial dos Rótulos",
                    save_path=plots_dir / "class_distribution_raw.png" if save_plots else None,
                    show=show_plots,
                ),
            ),
            (
                "class_distribution_train_balanced",
                plot_class_distribution(
                    splits.train_df_balanced,
                    title="Distribuição do Conjunto de Treino Balanceado",
                    save_path=(
                        plots_dir / "class_distribution_train_balanced.png" if save_plots else None
                    ),
                    show=show_plots,
                ),
            ),
            (
                "training_history",
                plot_training_history(
                    history.history,
                    save_path=plots_dir / "training_history.png" if save_plots else None,
                    show=show_plots,
                ),
            ),
            (
                "roc_curve",
                plot_roc_curve(
                    eval_result,
                    save_path=plots_dir / "roc_curve.png" if save_plots else None,
                    show=show_plots,
                ),
            ),
            (
                "confusion_matrix",
                plot_confusion_matrix(
                    eval_result,
                    save_path=plots_dir / "confusion_matrix.png" if save_plots else None,
                    show=show_plots,
                ),
            ),
        ]
        for key, path in plot_specs:
            if path is not None:
                saved_plots[key] = str(path)

    return {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "metrics_path": str(metrics_path),
        "plots": saved_plots,
        "evaluation": eval_result,
    }


def run_evaluation_pipeline(
    model_path: Path,
    config: PipelineConfig,
    threshold: float | None = None,
    save_plots: bool = True,
    show_plots: bool = False,
) -> EvaluationResult:
    """Carrega um modelo salvo e avalia sobre o split de teste."""
    set_global_seed(config.data.random_state)
    output_dir = ensure_dir(config.train.output_dir)

    splits = prepare_datasets(config.data)
    model = load_model(model_path)

    if threshold is None:
        val_probs = model.predict(splits.X_val, verbose=0).ravel()
        used_threshold = find_optimal_threshold(splits.y_val, val_probs)
        source = "validation"
    else:
        used_threshold = float(threshold)
        source = "explicit"

    test_probs = model.predict(splits.X_test, verbose=0).ravel()
    eval_result = evaluate_predictions(
        splits.y_test,
        test_probs,
        threshold=used_threshold,
        threshold_source=source,
    )
    save_metrics(eval_result, None, output_dir / "evaluation_metrics.json")

    if save_plots or show_plots:
        plots_dir = ensure_dir(output_dir / "plots")
        plot_roc_curve(
            eval_result,
            save_path=plots_dir / "eval_roc_curve.png" if save_plots else None,
            show=show_plots,
        )
        plot_confusion_matrix(
            eval_result,
            save_path=plots_dir / "eval_confusion_matrix.png" if save_plots else None,
            show=show_plots,
        )

    return eval_result


def _resolve_threshold(model_path: Path, explicit_threshold: float | None) -> float:
    """Obtém threshold explícito, do arquivo ``metrics.json`` irmão ou fallback ``0.5``."""
    if explicit_threshold is not None:
        return float(explicit_threshold)
    metrics_candidate = Path(model_path).parent / "metrics.json"
    if metrics_candidate.exists():
        try:
            payload = json.loads(metrics_candidate.read_text(encoding="utf-8"))
            if "optimal_threshold" in payload:
                return float(payload["optimal_threshold"])
        except (OSError, ValueError, TypeError):
            pass
    return 0.5


def _resolve_input_spec(
    model: Any,
    explicit_target_size: tuple[int, int] | None,
) -> tuple[tuple[int, int], int]:
    """Infere ``(altura, largura)`` e ``channels`` a partir do modelo quando omitidos."""
    input_shape = getattr(model, "input_shape", None)
    channels = 3
    inferred_size = (250, 200)
    if isinstance(input_shape, tuple) and len(input_shape) == 4:
        _, h, w, c = input_shape
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            inferred_size = (h, w)
        if isinstance(c, int) and c in (1, 3):
            channels = c
    return explicit_target_size or inferred_size, channels


def predict_image(
    model_path: Path,
    image_path: Path,
    threshold: float | None = None,
    target_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Executa inferência para uma única imagem facial."""
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada para predição: {img_path}")

    used_threshold = _resolve_threshold(model_path, threshold)
    model = load_model(model_path)
    resolved_size, channels = _resolve_input_spec(model, target_size)
    arr = preprocess_image(img_path, target_size=resolved_size, channels=channels)
    batch = np.expand_dims(arr, axis=0)
    prob_female = float(model.predict(batch, verbose=0).ravel()[0])
    predicted_label = int(prob_female >= used_threshold)

    return {
        "filename": img_path.name,
        "probability_female": prob_female,
        "threshold": used_threshold,
        "predicted_label": predicted_label,
        "predicted_class": CLASS_NAMES[predicted_label],
    }
