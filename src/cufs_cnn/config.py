"""Configurações estruturadas e validadas para o pipeline CUFS CNN."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CLASS_NAMES: tuple[str, str] = ("Masculino", "Feminino")


@dataclass
class DataConfig:
    """Parâmetros de carregamento, divisão e pré-processamento de dados."""

    photos_dir: Path = Path("data/raw/photos")
    labels_path: Path = Path("data/labels.csv")
    image_height: int = 250
    image_width: int = 200
    channels: int = 3
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    oversample_train: bool = True
    random_state: int = 23
    kaggle_dataset: str = "arbazkhan971/cuhk-face-sketch-database-cufs"

    def __post_init__(self) -> None:
        self.photos_dir = Path(self.photos_dir)
        self.labels_path = Path(self.labels_path)
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("As dimensões da imagem devem ser positivas.")
        if self.channels not in (1, 3):
            raise ValueError("O número de canais deve ser 1 ou 3.")
        for ratio_name, ratio_val in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not 0.0 < ratio_val < 1.0:
                raise ValueError(f"{ratio_name} deve estar entre 0 e 1 (recebido {ratio_val}).")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"A soma de train_ratio + val_ratio + test_ratio deve ser 1.0 (atual: {total:.4f})."
            )

    @property
    def image_size(self) -> tuple[int, int]:
        """Retorna o tamanho alvo no formato (altura, largura)."""
        return (self.image_height, self.image_width)

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Retorna o formato de entrada esperado pela CNN (altura, largura, canais)."""
        return (self.image_height, self.image_width, self.channels)


@dataclass
class ModelConfig:
    """Hiperparâmetros arquiteturais da Rede Neural Convolucional."""

    conv_filters: tuple[int, ...] = (32, 64, 128)
    kernel_size: tuple[int, int] = (3, 3)
    dense_units: int = 64
    dropout_rate: float = 0.5
    learning_rate: float = 1e-3
    l2_reg: float = 0.0
    use_augmentation: bool = False

    def __post_init__(self) -> None:
        self.conv_filters = tuple(self.conv_filters)
        self.kernel_size = (int(self.kernel_size[0]), int(self.kernel_size[1]))
        if not self.conv_filters or any(f <= 0 for f in self.conv_filters):
            raise ValueError("conv_filters deve conter inteiros positivos.")
        if self.kernel_size[0] <= 0 or self.kernel_size[1] <= 0:
            raise ValueError("kernel_size deve conter dimensões positivas.")
        if self.dense_units <= 0:
            raise ValueError("dense_units deve ser positivo.")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError("dropout_rate deve estar no intervalo [0.0, 1.0).")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate deve ser positivo.")
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg não pode ser negativo.")


@dataclass
class TrainConfig:
    """Parâmetros de treinamento e persistência de artefatos."""

    epochs: int = 20
    batch_size: int = 32
    early_stopping_patience: int = 5
    output_dir: Path = Path("artifacts")

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.epochs <= 0:
            raise ValueError("epochs deve ser positivo.")
        if self.batch_size <= 0:
            raise ValueError("batch_size deve ser positivo.")
        if self.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience deve ser positivo.")


@dataclass
class PipelineConfig:
    """Configuração agregada para execução completa de treino e avaliação."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serializa a configuração para dicionário compatível com JSON."""

        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, tuple):
                return list(obj)
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_convert(v) for v in obj]
            return obj

        return _convert(asdict(self))

    def save_json(self, path: Path) -> Path:
        """Persiste a configuração em arquivo JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target

    @classmethod
    def from_json(cls, path: Path) -> PipelineConfig:
        """Carrega configuração a partir de um arquivo JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        data_raw = dict(raw.get("data", {}))
        model_raw = dict(raw.get("model", {}))
        train_raw = dict(raw.get("train", {}))

        if "conv_filters" in model_raw:
            model_raw["conv_filters"] = tuple(model_raw["conv_filters"])
        if "kernel_size" in model_raw:
            ks = model_raw["kernel_size"]
            model_raw["kernel_size"] = (int(ks[0]), int(ks[1]))

        return cls(
            data=DataConfig(**data_raw),
            model=ModelConfig(**model_raw),
            train=TrainConfig(**train_raw),
        )
