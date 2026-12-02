"""Interface de linha de comando (CLI) local para o pipeline CUFS CNN."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from cufs_cnn import __version__
from cufs_cnn.config import DataConfig, ModelConfig, PipelineConfig, TrainConfig
from cufs_cnn.data import (
    download_cufs_dataset,
    generate_labels_from_filenames,
    validate_dataset,
)
from cufs_cnn.pipeline import (
    predict_image,
    run_evaluation_pipeline,
    run_training_pipeline,
)
from cufs_cnn.utils import setup_logging


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--photos-dir",
        type=Path,
        default=Path("data/raw/photos"),
        help="Diretório contendo as imagens do dataset CUFS.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=Path("data/labels.csv"),
        help="Caminho para o CSV de rótulos (filename,label).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser principal da CLI ``cufs-cnn``."""
    parser = argparse.ArgumentParser(
        prog="cufs-cnn",
        description="Classificação binária de imagens faciais no dataset CUFS usando CNN.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nível de verbosidade dos logs.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcomando: download
    p_download = subparsers.add_parser(
        "download",
        help="Baixa e extrai o dataset CUFS via Kaggle CLI.",
    )
    p_download.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Diretório de destino para download e extração.",
    )
    p_download.add_argument(
        "--dataset",
        default="arbazkhan971/cuhk-face-sketch-database-cufs",
        help="Slug do dataset no Kaggle.",
    )
    p_download.add_argument(
        "--force",
        action="store_true",
        help="Força novo download mesmo que o diretório já contenha imagens.",
    )

    # Subcomando: validate
    p_validate = subparsers.add_parser(
        "validate",
        help="Valida integridade entre imagens e arquivo labels.csv.",
    )
    _add_data_args(p_validate)
    p_validate.add_argument(
        "--auto-generate",
        action="store_true",
        help="Gera automaticamente o arquivo CSV a partir dos prefixos m/f das imagens.",
    )

    # Subcomando: train
    p_train = subparsers.add_parser(
        "train",
        help="Executa treinamento, calibração em validação e avaliação da CNN localmente.",
    )
    _add_data_args(p_train)
    p_train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--learning-rate", type=float, default=1e-3)
    p_train.add_argument("--dropout", type=float, default=0.5)
    p_train.add_argument("--l2-reg", type=float, default=0.0)
    p_train.add_argument(
        "--augment",
        action="store_true",
        help="Ativa camadas de data augmentation (flip, rotação e zoom) no treino.",
    )
    p_train.add_argument(
        "--no-oversample",
        action="store_true",
        help="Desativa oversampling da classe minoritária no conjunto de treino.",
    )
    p_train.add_argument("--seed", type=int, default=23)
    p_train.add_argument(
        "--synthetic",
        action="store_true",
        help="Gera e utiliza dataset sintético local para validação rápida sem Kaggle.",
    )
    p_train.add_argument(
        "--no-plots",
        action="store_true",
        help="Não salva gráficos PNG em artifacts/plots.",
    )

    # Subcomando: evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Avalia um modelo .keras salvo no conjunto de teste.",
    )
    p_eval.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.keras"),
        help="Caminho do modelo .keras salvo.",
    )
    _add_data_args(p_eval)
    p_eval.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p_eval.add_argument("--threshold", type=float, default=None)
    p_eval.add_argument("--seed", type=int, default=23)
    p_eval.add_argument("--no-plots", action="store_true")

    # Subcomando: predict
    p_predict = subparsers.add_parser(
        "predict",
        help="Executa predição em uma imagem individual.",
    )
    p_predict.add_argument("--model-path", type=Path, default=Path("artifacts/model.keras"))
    p_predict.add_argument("--image", type=Path, required=True)
    p_predict.add_argument("--threshold", type=float, default=None)

    # Subcomando: notebook
    p_nb = subparsers.add_parser(
        "notebook",
        help="Inicia servidor Jupyter local ou para acesso remoto.",
    )
    p_nb.add_argument("--host", default="127.0.0.1")
    p_nb.add_argument("--port", type=int, default=8888)
    p_nb.add_argument("--no-browser", action="store_true")
    p_nb.add_argument("--lab", action="store_true", help="Inicia JupyterLab em vez de Notebook.")
    p_nb.add_argument("--notebook-dir", type=Path, default=Path("notebooks"))

    return parser


def _cmd_download(args: argparse.Namespace) -> int:
    photos_dir = download_cufs_dataset(
        output_dir=args.output_dir,
        dataset_slug=args.dataset,
        force=args.force,
    )
    print(f"Dataset pronto em: {photos_dir}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.auto_generate:
        generate_labels_from_filenames(args.photos_dir, args.labels_path)

    report = validate_dataset(args.photos_dir, args.labels_path)
    summary = {
        "is_valid": report.is_valid,
        "total_rows": report.total_rows,
        "unique_filenames": report.unique_filenames,
        "class_counts": report.class_counts,
        "missing_files_count": len(report.missing_files),
        "unlabeled_files_count": len(report.unlabeled_files),
        "prefix_anomalies": report.prefix_anomalies,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report.is_valid else 1


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        data=DataConfig(
            photos_dir=args.photos_dir,
            labels_path=args.labels_path,
            oversample_train=not args.no_oversample,
            random_state=args.seed,
        ),
        model=ModelConfig(
            dropout_rate=args.dropout,
            learning_rate=args.learning_rate,
            l2_reg=args.l2_reg,
            use_augmentation=args.augment,
        ),
        train=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            output_dir=args.output_dir,
        ),
    )
    result = run_training_pipeline(
        cfg,
        use_synthetic=args.synthetic,
        save_plots=not args.no_plots,
        show_plots=False,
    )
    eval_res = result["evaluation"]
    print(f"Modelo salvo em: {result['model_path']}")
    print(f"Métricas salvas em: {result['metrics_path']}")
    print(f"ROC-AUC (teste): {eval_res.roc_auc}")
    print(
        f"Threshold ótimo ({eval_res.threshold_source}): {eval_res.optimal_threshold:.4f}"
    )
    print(f"Acurácia (teste): {eval_res.accuracy:.4f}")
    print("\nRelatório de Classificação (Teste):")
    print(eval_res.classification_report_text)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = PipelineConfig(
        data=DataConfig(
            photos_dir=args.photos_dir,
            labels_path=args.labels_path,
            random_state=args.seed,
        ),
        train=TrainConfig(output_dir=args.output_dir),
    )
    eval_res = run_evaluation_pipeline(
        model_path=args.model_path,
        config=cfg,
        threshold=args.threshold,
        save_plots=not args.no_plots,
        show_plots=False,
    )
    print(f"ROC-AUC: {eval_res.roc_auc}")
    print(f"Threshold ({eval_res.threshold_source}): {eval_res.optimal_threshold:.4f}")
    print(f"Acurácia: {eval_res.accuracy:.4f}")
    print(eval_res.classification_report_text)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    pred = predict_image(
        model_path=args.model_path,
        image_path=args.image,
        threshold=args.threshold,
    )
    print(json.dumps(pred, indent=2, ensure_ascii=False))
    return 0


def _cmd_notebook(args: argparse.Namespace) -> int:
    subapp = "lab" if args.lab else "notebook"
    cmd: list[str] = [
        sys.executable,
        "-m",
        "jupyter",
        subapp,
        f"--ServerApp.ip={args.host}",
        f"--ServerApp.port={args.port}",
        f"--ServerApp.root_dir={args.notebook_dir}",
    ]
    if args.no_browser:
        cmd.append("--no-browser")
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada principal da CLI ``cufs-cnn``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    handlers: dict[str, Any] = {
        "download": _cmd_download,
        "validate": _cmd_validate,
        "train": _cmd_train,
        "evaluate": _cmd_evaluate,
        "predict": _cmd_predict,
        "notebook": _cmd_notebook,
    }
    handler = handlers[args.command]
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
