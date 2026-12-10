"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from chilli_disease.config import DEFAULT_CLASSES, DataConfig, load_config


def test_default_yaml_loads_cleanly() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.seed == 42
    assert cfg.data.classes == DEFAULT_CLASSES
    assert len(cfg.data.classes) == 6
    assert cfg.training.model_name == "efficientnet_b4"
    assert cfg.training.stage1.epochs == 5
    assert cfg.training.stage2.epochs == 10


def test_invalid_split_ratios_raise() -> None:
    bad = DataConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.1)
    with pytest.raises(ValueError, match="sum to 1.0"):
        bad.validate_ratios()


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("configs/does_not_exist.yaml"))
