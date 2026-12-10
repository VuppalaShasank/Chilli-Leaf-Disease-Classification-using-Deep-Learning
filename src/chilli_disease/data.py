"""Dataset inspection, stratified splitting, transforms, and DataLoaders."""

from __future__ import annotations

import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from chilli_disease.config import (
    DEFAULT_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    AugmentationConfig,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


def _list_images(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def compute_class_distribution(
    dataset_root: str | Path,
    classes: tuple[str, ...] | list[str] | None = None,
) -> dict[str, int]:
    """Count images per class folder under `dataset_root`."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    if classes is None:
        target_classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    else:
        target_classes = list(classes)

    counts: dict[str, int] = {}
    for cls in target_classes:
        cls_dir = root / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        counts[cls] = len(_list_images(cls_dir))
    return counts


def split_dataset(
    raw_dir: str | Path,
    split_dir: str | Path,
    classes: tuple[str, ...] | list[str] = DEFAULT_CLASSES,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, dict[str, int]]:
    """Create stratified train/val/test folders from class subdirectories."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    raw_path = Path(raw_dir)
    out_path = Path(split_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_path}")

    if overwrite and out_path.exists():
        shutil.rmtree(out_path)

    for phase in ("train", "val", "test"):
        for cls in classes:
            (out_path / phase / cls).mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    val_test_ratio = val_ratio + test_ratio
    test_fraction_of_temp = test_ratio / val_test_ratio

    for cls in classes:
        cls_dir = raw_path / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder in raw_dir: {cls_dir}")
        images = _list_images(cls_dir)
        if len(images) < 3:
            raise ValueError(
                f"Class '{cls}' has only {len(images)} images; need at least 3 to split."
            )

        train_imgs, temp_imgs = train_test_split(
            images, test_size=val_test_ratio, random_state=seed, shuffle=True
        )
        val_imgs, test_imgs = train_test_split(
            temp_imgs, test_size=test_fraction_of_temp, random_state=seed, shuffle=True
        )

        phase_map = {"train": train_imgs, "val": val_imgs, "test": test_imgs}
        for phase, files in phase_map.items():
            dest_dir = out_path / phase / cls
            for src_file in files:
                dest_file = dest_dir / src_file.name
                if not dest_file.exists():
                    shutil.copy2(src_file, dest_file)
            summary[phase][cls] = len(files)

    return summary


def build_transforms(
    img_size: int = 224,
    augmentation: AugmentationConfig | None = None,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training and evaluation torchvision transform pipelines."""
    aug = augmentation or AugmentationConfig()
    train_ops: list[object] = [transforms.Resize((img_size, img_size))]
    if aug.horizontal_flip:
        train_ops.append(transforms.RandomHorizontalFlip())
    if aug.rotation_degrees > 0:
        train_ops.append(transforms.RandomRotation(aug.rotation_degrees))
    if aug.brightness > 0 or aug.contrast > 0 or aug.saturation > 0:
        train_ops.append(
            transforms.ColorJitter(
                brightness=aug.brightness,
                contrast=aug.contrast,
                saturation=aug.saturation,
            )
        )
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(train_ops), eval_transform


def create_dataloaders(
    split_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    augmentation: AugmentationConfig | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, DataLoader], dict[str, datasets.ImageFolder]]:
    """Build ImageFolder datasets and DataLoaders for train, val, and test splits."""
    root = Path(split_dir)
    train_tf, eval_tf = build_transforms(img_size=img_size, augmentation=augmentation)

    split_transforms = {"train": train_tf, "val": eval_tf, "test": eval_tf}
    image_datasets: dict[str, datasets.ImageFolder] = {}
    dataloaders: dict[str, DataLoader] = {}

    for phase, tf in split_transforms.items():
        phase_dir = root / phase
        if not phase_dir.is_dir():
            raise FileNotFoundError(f"Expected split folder not found: {phase_dir}")
        ds = datasets.ImageFolder(phase_dir, transform=tf)
        image_datasets[phase] = ds
        dataloaders[phase] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(phase == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return dataloaders, image_datasets
