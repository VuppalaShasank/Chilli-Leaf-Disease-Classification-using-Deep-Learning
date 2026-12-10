"""CLI to split raw class-organized images into stratified train/val/test folders."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chilli_disease.config import load_config  # noqa: E402
from chilli_disease.data import compute_class_distribution, split_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stratified 70/15/15 train/val/test dataset splitter."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/default.yaml"), help="Path to YAML config."
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="Raw dataset root.")
    parser.add_argument("--split-dir", type=Path, default=None, help="Output split root.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--overwrite", action="store_true", help="Remove existing split directory before splitting."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)
    raw_dir = args.raw_dir or cfg.data.raw_dir
    split_dir = args.split_dir or cfg.data.split_dir
    seed = args.seed if args.seed is not None else cfg.seed

    counts = compute_class_distribution(raw_dir, classes=cfg.data.classes)
    print("Raw class distribution:")
    for cls, count in counts.items():
        print(f"  {cls}: {count}")

    summary = split_dataset(
        raw_dir=raw_dir,
        split_dir=split_dir,
        classes=cfg.data.classes,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        seed=seed,
        overwrite=args.overwrite,
    )
    print(f"\nDataset split complete at: {split_dir}")
    for phase, cls_counts in summary.items():
        total = sum(cls_counts.values())
        print(f"  {phase}: {total} images ({cls_counts})")


if __name__ == "__main__":
    main()
