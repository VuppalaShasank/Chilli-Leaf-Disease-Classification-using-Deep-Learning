"""Configuration defaults and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CLASSES: tuple[str, ...] = (
    "Bacterial Spot",
    "Cercospora Leaf Spot",
    "Curl Virus",
    "Healthy Leaf",
    "Nutrition Deficiency",
    "White spot",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class StageConfig:
    """Hyperparameters for a single training stage."""

    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 0.0


@dataclass
class DataConfig:
    """Dataset paths, loader settings, and stratified split ratios."""

    raw_dir: Path = Path("data/raw")
    split_dir: Path = Path("data/splits")
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    classes: tuple[str, ...] = DEFAULT_CLASSES

    def validate_ratios(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f}."
            )


@dataclass
class AugmentationConfig:
    """Training-time image augmentation parameters."""

    horizontal_flip: bool = True
    rotation_degrees: int = 8
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.15


@dataclass
class TrainingConfig:
    """Model and two-stage training configuration."""

    model_name: str = "efficientnet_b4"
    pretrained: bool = True
    use_amp: bool = True
    dropout: float = 0.3
    hidden_units: int | None = None
    stage1: StageConfig = field(default_factory=lambda: StageConfig(epochs=5, lr=1e-3))
    stage2: StageConfig = field(default_factory=lambda: StageConfig(epochs=10, lr=1e-4))


@dataclass
class HPTConfig:
    """Hyperparameter search space for classifier head tuning."""

    stage1_epochs: int = 4
    stage2_epochs: int = 8
    lr_choices: tuple[float, ...] = (1e-3, 3e-4)
    dropout_choices: tuple[float, ...] = (0.3, 0.5)
    hidden_units_choices: tuple[int, ...] = (256, 512)
    stage2_lr: float = 1e-4


@dataclass
class OutputConfig:
    """Output directories for checkpoints and evaluation artifacts."""

    checkpoint_dir: Path = Path("checkpoints")
    results_dir: Path = Path("results")


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    hpt: HPTConfig = field(default_factory=HPTConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file, falling back to defaults."""
    raw: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as fp:
            loaded = yaml.safe_load(fp) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping at root of {cfg_path}")
        raw = loaded

    data_raw = raw.get("data", {})
    aug_raw = raw.get("augmentation", {})
    jitter_raw = aug_raw.get("color_jitter", {})
    train_raw = raw.get("training", {})
    hpt_raw = raw.get("hpt", {})
    out_raw = raw.get("output", {})

    data_cfg = DataConfig(
        raw_dir=Path(data_raw.get("raw_dir", "data/raw")),
        split_dir=Path(data_raw.get("split_dir", "data/splits")),
        img_size=int(data_raw.get("img_size", 224)),
        batch_size=int(data_raw.get("batch_size", 32)),
        num_workers=int(data_raw.get("num_workers", 4)),
        train_ratio=float(data_raw.get("train_ratio", 0.70)),
        val_ratio=float(data_raw.get("val_ratio", 0.15)),
        test_ratio=float(data_raw.get("test_ratio", 0.15)),
        classes=tuple(data_raw.get("classes", DEFAULT_CLASSES)),
    )
    data_cfg.validate_ratios()

    aug_cfg = AugmentationConfig(
        horizontal_flip=bool(aug_raw.get("horizontal_flip", True)),
        rotation_degrees=int(aug_raw.get("rotation_degrees", 8)),
        brightness=float(jitter_raw.get("brightness", 0.15)),
        contrast=float(jitter_raw.get("contrast", 0.15)),
        saturation=float(jitter_raw.get("saturation", 0.15)),
    )

    s1_raw = train_raw.get("stage1", {})
    s2_raw = train_raw.get("stage2", {})
    train_cfg = TrainingConfig(
        model_name=str(train_raw.get("model_name", "efficientnet_b4")),
        pretrained=bool(train_raw.get("pretrained", True)),
        use_amp=bool(train_raw.get("use_amp", True)),
        dropout=float(train_raw.get("dropout", 0.3)),
        hidden_units=(
            int(train_raw["hidden_units"])
            if train_raw.get("hidden_units") is not None
            else None
        ),
        stage1=StageConfig(
            epochs=int(s1_raw.get("epochs", 5)),
            lr=float(s1_raw.get("lr", 1e-3)),
            weight_decay=float(s1_raw.get("weight_decay", 0.0)),
        ),
        stage2=StageConfig(
            epochs=int(s2_raw.get("epochs", 10)),
            lr=float(s2_raw.get("lr", 1e-4)),
            weight_decay=float(s2_raw.get("weight_decay", 0.0)),
        ),
    )

    hpt_cfg = HPTConfig(
        stage1_epochs=int(hpt_raw.get("stage1_epochs", 4)),
        stage2_epochs=int(hpt_raw.get("stage2_epochs", 8)),
        lr_choices=tuple(float(x) for x in hpt_raw.get("lr_choices", (1e-3, 3e-4))),
        dropout_choices=tuple(float(x) for x in hpt_raw.get("dropout_choices", (0.3, 0.5))),
        hidden_units_choices=tuple(
            int(x) for x in hpt_raw.get("hidden_units_choices", (256, 512))
        ),
        stage2_lr=float(hpt_raw.get("stage2_lr", 1e-4)),
    )

    out_cfg = OutputConfig(
        checkpoint_dir=Path(out_raw.get("checkpoint_dir", "checkpoints")),
        results_dir=Path(out_raw.get("results_dir", "results")),
    )

    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=data_cfg,
        augmentation=aug_cfg,
        training=train_cfg,
        hpt=hpt_cfg,
        output=out_cfg,
    )
