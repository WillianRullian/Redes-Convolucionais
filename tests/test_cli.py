"""Testes ponta a ponta da CLI local cufs_cnn."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cufs_cnn.cli import main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "2.0.0" in captured.out


def test_cli_validate_synthetic(
    synthetic_cufs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    photos_dir, labels_path = synthetic_cufs
    rc = main(
        [
            "validate",
            "--photos-dir",
            str(photos_dir),
            "--labels-path",
            str(labels_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_valid"] is True
    assert payload["total_rows"] == 36


def test_cli_synthetic_train_evaluate_and_predict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "run_out"
    rc_train = main(
        [
            "train",
            "--synthetic",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc_train == 0
    assert (out_dir / "model.keras").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "plots" / "roc_curve.png").exists()

    sample_img = next((out_dir / "synthetic_data" / "photos").glob("*.jpg"))
    _ = capsys.readouterr()
    rc_eval = main(
        [
            "evaluate",
            "--model-path",
            str(out_dir / "model.keras"),
            "--photos-dir",
            str(out_dir / "synthetic_data" / "photos"),
            "--labels-path",
            str(out_dir / "synthetic_data" / "labels.csv"),
            "--output-dir",
            str(out_dir),
            "--no-plots",
        ]
    )
    assert rc_eval == 0
    assert (out_dir / "evaluation_metrics.json").exists()

    _ = capsys.readouterr()
    rc_pred = main(
        [
            "predict",
            "--model-path",
            str(out_dir / "model.keras"),
            "--image",
            str(sample_img),
        ]
    )
    assert rc_pred == 0
    pred_payload = json.loads(capsys.readouterr().out)
    assert pred_payload["filename"] == sample_img.name
    assert pred_payload["predicted_label"] in (0, 1)
    assert 0.0 <= pred_payload["probability_female"] <= 1.0
