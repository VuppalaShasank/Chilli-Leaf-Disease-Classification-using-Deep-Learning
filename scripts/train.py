"""CLI for two-stage transfer learning and optional HPT on Chilli Leaf Disease."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chilli_disease.config import load_config  # noqa: E402
from chilli_disease.data import create_dataloaders  # noqa: E402
from chilli_disease.evaluator import (  # noqa: E402
    evaluate_model,
    save_evaluation_plots,
    save_evaluation_report,
)
from chilli_disease.models import SUPPORTED_MODELS, build_model, normalize_model_name  # noqa: E402
from chilli_disease.trainer import run_hpt_search, train_two_stage  # noqa: E402
from chilli_disease.utils import get_device, load_checkpoint, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN backbone using two-stage transfer learning."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=SUPPORTED_MODELS,
        help="Model architecture to train.",
    )
    parser.add_argument("--split-dir", type=Path, default=None, help="Train/val/test root.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--hpt", action="store_true", help="Run Stage-1 HPT grid search + Stage-2.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)

    if args.model:
        cfg.training.model_name = normalize_model_name(args.model)
    if args.split_dir:
        cfg.data.split_dir = args.split_dir
    if args.checkpoint_dir:
        cfg.output.checkpoint_dir = args.checkpoint_dir
    if args.results_dir:
        cfg.output.results_dir = args.results_dir
    if args.stage1_epochs is not None:
        cfg.training.stage1.epochs = args.stage1_epochs
    if args.stage2_epochs is not None:
        cfg.training.stage2.epochs = args.stage2_epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
    if args.no_pretrained:
        cfg.training.pretrained = False

    set_seed(cfg.seed)
    device = get_device(args.device)
    print(f"Using device: {device} | Model: {cfg.training.model_name}")

    loaders, datasets = create_dataloaders(
        split_dir=cfg.data.split_dir,
        img_size=cfg.data.img_size,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        augmentation=cfg.augmentation,
        pin_memory=(device.type == "cuda"),
    )
    classes = datasets["train"].classes

    if args.hpt:
        best_trial, _trials, ckpt_path = run_hpt_search(
            cfg=cfg,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            device=device,
            num_classes=len(classes),
        )
        print(f"Best HPT config: {best_trial}")
        eval_model = build_model(
            model_name=cfg.training.model_name,
            num_classes=len(classes),
            pretrained=False,
            dropout=best_trial["dropout"],
            hidden_units=best_trial["hidden_units"],
        ).to(device)
        load_checkpoint(eval_model, ckpt_path, device=device)
        prefix = f"{cfg.training.model_name}_hpt"
    else:
        eval_model, history, ckpt_path = train_two_stage(
            cfg=cfg,
            train_loader=loaders["train"],
            val_loader=loaders["val"],
            device=device,
            num_classes=len(classes),
        )
        print(
            f"Stage-1 Best Val Acc: {history['stage1'].best_val_acc:.4f} | "
            f"Stage-2 Best Val Acc: {history['stage2'].best_val_acc:.4f}"
        )
        prefix = f"{cfg.training.model_name}_baseline"

    result = evaluate_model(eval_model, loaders["test"], classes=classes, device=device)
    print(f"Checkpoint saved: {ckpt_path}")
    print(f"Test Metrics: {result.summary_dict()}")

    out_dir = Path(cfg.output.results_dir) / cfg.training.model_name
    save_evaluation_report(result, out_dir, prefix=prefix)
    save_evaluation_plots(result, out_dir, prefix=prefix)


if __name__ == "__main__":
    main()
