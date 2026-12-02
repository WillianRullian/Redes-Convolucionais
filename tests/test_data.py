"""Testes para carregamento, validação, pré-processamento e anti-leakage em cufs_cnn.data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cufs_cnn.config import DataConfig
from cufs_cnn.data import (
    generate_labels_from_filenames,
    load_labels,
    prepare_datasets,
    preprocess_image,
    split_dataframe,
    validate_dataset,
)


def test_load_labels_validation(tmp_path: Path) -> None:
    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("file,target\na.jpg,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="colunas"):
        load_labels(bad_cols)

    bad_vals = tmp_path / "bad_vals.csv"
    bad_vals.write_text("filename,label\na.jpg,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Rótulos inválidos"):
        load_labels(bad_vals)


def test_validate_dataset_detects_missing_and_prefix_anomalies(
    synthetic_cufs: tuple[Path, Path],
) -> None:
    photos_dir, labels_path = synthetic_cufs
    report = validate_dataset(photos_dir, labels_path)
    assert report.is_valid
    assert report.total_rows == 36
    assert report.class_counts == {0: 24, 1: 12}

    df = pd.read_csv(labels_path)
    df.loc[0, "label"] = 1  # m-001-01.jpg marcado como 1
    df = pd.concat(
        [df, pd.DataFrame([{"filename": "nao-existe.jpg", "label": 0}])],
        ignore_index=True,
    )
    bad_csv = labels_path.parent / "labels_anom.csv"
    df.to_csv(bad_csv, index=False)

    bad_report = validate_dataset(photos_dir, bad_csv)
    assert not bad_report.is_valid
    assert "nao-existe.jpg" in bad_report.missing_files
    assert any(item["filename"] == "m-001-01.jpg" for item in bad_report.prefix_anomalies)


def test_preprocess_image_shape_and_range(synthetic_cufs: tuple[Path, Path]) -> None:
    photos_dir, _ = synthetic_cufs
    sample = next(photos_dir.glob("*.jpg"))
    arr = preprocess_image(sample, target_size=(250, 200))
    assert arr.shape == (250, 200, 3)
    assert arr.dtype == np.float32
    assert float(arr.min()) >= 0.0
    assert float(arr.max()) <= 1.0

    gray = preprocess_image(sample, target_size=(64, 48), channels=1)
    assert gray.shape == (64, 48, 1)


def test_prepare_datasets_rejects_duplicate_filenames(
    synthetic_cufs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    photos_dir, labels_path = synthetic_cufs
    df = pd.read_csv(labels_path)
    dup_csv = tmp_path / "dup_labels.csv"
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(dup_csv, index=False)

    cfg = DataConfig(photos_dir=photos_dir, labels_path=dup_csv, image_height=64, image_width=48)
    with pytest.raises(ValueError, match="duplicados"):
        prepare_datasets(cfg)


def test_prepare_datasets_prevents_train_val_test_leakage(
    synthetic_cufs: tuple[Path, Path],
) -> None:
    photos_dir, labels_path = synthetic_cufs
    cfg = DataConfig(
        photos_dir=photos_dir,
        labels_path=labels_path,
        image_height=64,
        image_width=48,
        oversample_train=True,
        random_state=23,
    )
    splits = prepare_datasets(cfg)

    train_set = set(splits.train_files)
    val_set = set(splits.val_files)
    test_set = set(splits.test_files)

    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    # Oversampling aplicado apenas ao treino deve equalizar classes no treino
    unique, counts = np.unique(splits.y_train, return_counts=True)
    assert (
        dict(zip(unique.tolist(), counts.tolist(), strict=True))[0]
        == dict(zip(unique.tolist(), counts.tolist(), strict=True))[1]
    )
    assert splits.X_train.shape[1:] == (64, 48, 3)


def test_split_dataframe_stratification(synthetic_cufs: tuple[Path, Path]) -> None:
    _, labels_path = synthetic_cufs
    df = load_labels(labels_path)
    train_df, val_df, test_df = split_dataframe(df, random_state=23)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert set(val_df["label"].unique()) == {0, 1}
    assert set(test_df["label"].unique()) == {0, 1}


def test_generate_labels_from_filenames(
    synthetic_cufs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    photos_dir, _ = synthetic_cufs
    out_csv = tmp_path / "generated.csv"
    df = generate_labels_from_filenames(photos_dir, out_csv)
    assert out_csv.exists()
    assert len(df) == 36
    assert set(df["label"].unique()) == {0, 1}
