"""Carregamento, validação, divisão estratificada, download e pré-processamento do CUFS."""

from __future__ import annotations

import logging
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from cufs_cnn.config import DataConfig

logger = logging.getLogger("cufs_cnn.data")

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class DatasetSplits:
    """Conjuntos de dados prontos para treinamento, validação e teste."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_files: list[str]
    val_files: list[str]
    test_files: list[str]
    raw_df: pd.DataFrame
    train_df_balanced: pd.DataFrame


@dataclass
class ValidationReport:
    """Resultado detalhado da auditoria entre ``labels.csv`` e o diretório de fotos."""

    total_rows: int
    unique_filenames: int
    duplicate_filenames: list[str]
    class_counts: dict[int, int]
    missing_files: list[str]
    unlabeled_files: list[str]
    prefix_anomalies: list[dict[str, object]]

    @property
    def is_valid(self) -> bool:
        """Indica se todos os arquivos rotulados existem e não há duplicatas."""
        return len(self.missing_files) == 0 and len(self.duplicate_filenames) == 0


def load_labels(labels_path: Path) -> pd.DataFrame:
    """Carrega e valida o CSV de rótulos no formato ``filename,label``."""
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de rótulos não encontrado: {path}")

    df = pd.read_csv(path)
    expected = {"filename", "label"}
    if not expected.issubset(df.columns):
        raise ValueError(
            f"O arquivo {path} deve conter as colunas {sorted(expected)}. "
            f"Colunas encontradas: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError(f"O arquivo de rótulos {path} está vazio.")

    df = df[["filename", "label"]].copy()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)

    invalid_labels = set(df["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(
            f"Rótulos inválidos encontrados: {sorted(invalid_labels)}. Esperado 0 ou 1."
        )
    return df


def validate_dataset(photos_dir: Path, labels_path: Path) -> ValidationReport:
    """Audita integridade entre imagens em disco e rótulos do CSV."""
    photos_path = Path(photos_dir)
    if not photos_path.exists():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {photos_path}")

    df = load_labels(labels_path)
    available_files = {
        p.name
        for p in photos_path.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    }

    filename_counts = df["filename"].value_counts()
    duplicates = sorted(filename_counts[filename_counts > 1].index.tolist())

    labeled_set = set(df["filename"].tolist())
    missing = sorted(labeled_set - available_files)
    unlabeled = sorted(available_files - labeled_set)

    prefix_anomalies: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        lower_name = str(row.filename).lower()
        if lower_name.startswith("m") and int(row.label) == 1:
            prefix_anomalies.append({"filename": row.filename, "label": int(row.label)})
        elif lower_name.startswith("f") and int(row.label) == 0:
            prefix_anomalies.append({"filename": row.filename, "label": int(row.label)})

    counts = {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    return ValidationReport(
        total_rows=len(df),
        unique_filenames=df["filename"].nunique(),
        duplicate_filenames=duplicates,
        class_counts=counts,
        missing_files=missing,
        unlabeled_files=unlabeled,
        prefix_anomalies=prefix_anomalies,
    )


def generate_labels_from_filenames(photos_dir: Path, output_csv: Path) -> pd.DataFrame:
    """Gera automaticamente ``labels.csv`` com base nos prefixos ``m`` (0) e ``f`` (1) do CUFS."""
    photos_path = Path(photos_dir)
    if not photos_path.exists():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {photos_path}")

    rows: list[dict[str, object]] = []
    for img_path in sorted(photos_path.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue
        prefix = img_path.name.lower()[0]
        if prefix == "m":
            label = 0
        elif prefix == "f":
            label = 1
        else:
            logger.warning("Ignorando arquivo sem prefixo m/f reconhecido: %s", img_path.name)
            continue
        rows.append({"filename": img_path.name, "label": label})

    if not rows:
        raise ValueError(f"Nenhuma imagem válida com prefixo m/f encontrada em {photos_path}.")

    df = pd.DataFrame(rows)
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    logger.info("Gerados %d rótulos automaticamente em %s.", len(df), target)
    return df


def preprocess_image(
    image_path: Path,
    target_size: tuple[int, int] = (250, 200),
    channels: int = 3,
) -> np.ndarray:
    """Carrega imagem, redimensiona para ``(altura, largura)`` e normaliza em ``[0, 1]``."""
    height, width = target_size
    mode = "L" if channels == 1 else "RGB"
    with Image.open(image_path) as img:
        converted = img.convert(mode)
        # PIL.Image.resize recebe (largura, altura), inverso do shape NumPy (altura, largura).
        resized = converted.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    if channels == 1 and arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)
    return arr


def split_dataframe(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 23,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide o DataFrame em treino, validação e teste mantendo estratificação por classe."""
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label"],
        random_state=random_state,
    )
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def oversample_minority(df: pd.DataFrame, random_state: int = 23) -> pd.DataFrame:
    """Aplica oversampling na classe minoritária apenas sobre o conjunto informado."""
    counts = df["label"].value_counts()
    if len(counts) < 2:
        return df.reset_index(drop=True)

    majority_label = int(counts.idxmax())
    minority_label = int(counts.idxmin())
    if counts[majority_label] == counts[minority_label]:
        return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    majority_df = df[df["label"] == majority_label]
    minority_df = df[df["label"] == minority_label]

    minority_upsampled = resample(
        minority_df,
        replace=True,
        n_samples=len(majority_df),
        random_state=random_state,
    )
    balanced = pd.concat([majority_df, minority_upsampled], ignore_index=True)
    return balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def _load_images_from_df(
    df: pd.DataFrame,
    photos_dir: Path,
    target_size: tuple[int, int],
    channels: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Carrega e empilha todas as imagens referenciadas por um DataFrame."""
    images = [
        preprocess_image(
            photos_dir / str(row.filename),
            target_size=target_size,
            channels=channels,
        )
        for row in df.itertuples(index=False)
    ]
    X = np.stack(images, axis=0)
    y = df["label"].to_numpy(dtype=np.int32)
    return X, y


def prepare_datasets(config: DataConfig) -> DatasetSplits:
    """Prepara splits sem vazamento de dados (oversampling restrito ao treino)."""
    report = validate_dataset(config.photos_dir, config.labels_path)
    if report.duplicate_filenames:
        preview = ", ".join(report.duplicate_filenames[:5])
        raise ValueError(
            f"{len(report.duplicate_filenames)} nomes de arquivos duplicados em "
            f"{config.labels_path}: {preview}"
        )
    if report.missing_files:
        preview = ", ".join(report.missing_files[:5])
        raise FileNotFoundError(
            f"{len(report.missing_files)} imagens listadas em {config.labels_path} "
            f"não foram encontradas em {config.photos_dir}: {preview}"
        )
    if report.prefix_anomalies:
        logger.warning(
            "Foram detectados %d possíveis desvios entre prefixo do arquivo e rótulo: %s",
            len(report.prefix_anomalies),
            report.prefix_anomalies,
        )

    raw_df = load_labels(config.labels_path)
    train_df, val_df, test_df = split_dataframe(
        raw_df,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        random_state=config.random_state,
    )

    if config.oversample_train:
        train_df_balanced = oversample_minority(train_df, random_state=config.random_state)
    else:
        train_df_balanced = train_df

    X_train, y_train = _load_images_from_df(
        train_df_balanced, config.photos_dir, config.image_size, config.channels
    )
    X_val, y_val = _load_images_from_df(
        val_df, config.photos_dir, config.image_size, config.channels
    )
    X_test, y_test = _load_images_from_df(
        test_df, config.photos_dir, config.image_size, config.channels
    )

    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_files=train_df_balanced["filename"].tolist(),
        val_files=val_df["filename"].tolist(),
        test_files=test_df["filename"].tolist(),
        raw_df=raw_df,
        train_df_balanced=train_df_balanced,
    )


def _locate_photos_dir(root: Path) -> Path:
    """Localiza o diretório ``photos`` após extração do arquivo compactado."""
    direct = root / "photos"
    if direct.is_dir():
        return direct
    for candidate in root.rglob("photos"):
        if candidate.is_dir():
            return candidate
    return root


def download_cufs_dataset(
    output_dir: Path,
    dataset_slug: str = "arbazkhan971/cuhk-face-sketch-database-cufs",
    force: bool = False,
) -> Path:
    """Baixa e extrai o dataset CUFS usando a CLI oficial do Kaggle."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    photos_dir = _locate_photos_dir(target_dir)

    if not force and photos_dir.is_dir() and any(photos_dir.iterdir()):
        logger.info("Dataset já existente em %s. Use force=True para baixar novamente.", photos_dir)
        return photos_dir

    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        raise RuntimeError(
            "CLI 'kaggle' não encontrada no PATH. Instale com `pip install -e \".[kaggle]\"` "
            "e configure ~/.kaggle/kaggle.json ou KAGGLE_USERNAME/KAGGLE_KEY."
        )

    cmd = [kaggle_bin, "datasets", "download", "-d", dataset_slug, "-p", str(target_dir)]
    if force:
        cmd.append("--force")

    logger.info("Baixando dataset '%s' para %s...", dataset_slug, target_dir)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "Falha ao baixar dataset via Kaggle CLI. Verifique suas credenciais em "
            "~/.kaggle/kaggle.json ou KAGGLE_USERNAME/KAGGLE_KEY.\n"
            f"Detalhes: {result.stderr or result.stdout}"
        )

    zip_files = list(target_dir.glob("*.zip"))
    if not zip_files:
        raise FileNotFoundError(f"Nenhum arquivo .zip encontrado em {target_dir} após o download.")

    for archive in zip_files:
        logger.info("Extraindo %s...", archive.name)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)

    return _locate_photos_dir(target_dir)


def create_synthetic_dataset(
    output_dir: Path,
    n_male: int = 30,
    n_female: int = 20,
    image_size: tuple[int, int] = (250, 200),
    seed: int = 23,
) -> tuple[Path, Path]:
    """Cria um dataset sintético compatível com CUFS para testes e smoke checks offline."""
    rng = np.random.default_rng(seed)
    base_dir = Path(output_dir)
    photos_dir = base_dir / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    height, width = image_size

    records: list[dict[str, object]] = []
    for idx in range(1, n_male + 1):
        filename = f"m-{idx:03d}-01.jpg"
        arr = rng.integers(25, 110, size=(height, width, 3), dtype=np.uint8)
        arr[:, :, 2] = np.clip(arr[:, :, 2] + 60, 0, 255)
        Image.fromarray(arr, mode="RGB").save(photos_dir / filename)
        records.append({"filename": filename, "label": 0})

    for idx in range(1, n_female + 1):
        filename = f"f-{idx:03d}-01.jpg"
        arr = rng.integers(140, 230, size=(height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = np.clip(arr[:, :, 0] + 20, 0, 255)
        Image.fromarray(arr, mode="RGB").save(photos_dir / filename)
        records.append({"filename": filename, "label": 1})

    labels_path = base_dir / "labels.csv"
    pd.DataFrame(records).to_csv(labels_path, index=False)
    return photos_dir, labels_path
