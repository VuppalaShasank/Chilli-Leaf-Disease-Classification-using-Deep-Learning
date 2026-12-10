"""Tests for dataset inspection, stratified splitting, and DataLoaders."""

from pathlib import Path

from PIL import Image

from chilli_disease.data import (
    compute_class_distribution,
    create_dataloaders,
    split_dataset,
)


def _create_synthetic_dataset(root: Path, classes: list[str], per_class: int = 20) -> None:
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = Image.new("RGB", (32, 32), color=(cls_idx * 40, i * 10 % 255, 100))
            img.save(cls_dir / f"img_{i:02d}.png")


def test_split_dataset_and_dataloaders(tmp_path: Path) -> None:
    classes = ["Class A", "Class B", "Class C"]
    raw_dir = tmp_path / "raw"
    split_dir = tmp_path / "splits"
    _create_synthetic_dataset(raw_dir, classes, per_class=20)

    counts = compute_class_distribution(raw_dir, classes=classes)
    assert counts == {"Class A": 20, "Class B": 20, "Class C": 20}

    summary = split_dataset(
        raw_dir=raw_dir,
        split_dir=split_dir,
        classes=classes,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert summary["train"] == {"Class A": 14, "Class B": 14, "Class C": 14}
    assert summary["val"] == {"Class A": 3, "Class B": 3, "Class C": 3}
    assert summary["test"] == {"Class A": 3, "Class B": 3, "Class C": 3}

    loaders, datasets = create_dataloaders(
        split_dir=split_dir,
        img_size=64,
        batch_size=4,
        num_workers=0,
    )
    assert len(datasets["train"]) == 42
    assert len(datasets["val"]) == 9
    assert len(datasets["test"]) == 9

    batch_x, batch_y = next(iter(loaders["train"]))
    assert batch_x.shape == (4, 3, 64, 64)
    assert batch_y.shape == (4,)
