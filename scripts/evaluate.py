"""CLI to evaluate a trained checkpoint on the test split."""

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
from chilli_disease.utils import get_device, load_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained model checkpoint.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--hidden-units", type=int, default=None, help="Set for HPT heads.")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)
    model_name = normalize_model_name(args.model)
    split_dir = args.split_dir or cfg.data.split_dir
    results_dir = args.results_dir or cfg.output.results_dir
    device = get_device(args.device)

    loaders, datasets = create_dataloaders(
        split_dir=split_dir,
        img_size=cfg.data.img_size,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    classes = datasets["test"].classes

    model = build_model(
        model_name=model_name,
        num_classes=len(classes),
        pretrained=False,
        dropout=args.dropout,
        hidden_units=args.hidden_units,
    ).to(device)
    load_checkpoint(model, args.checkpoint, device=device)

    result = evaluate_model(model, loaders["test"], classes=classes, device=device)
    print("Evaluation Summary:")
    for key, val in result.summary_dict().items():
        print(f"  {key}: {val}")

    out_dir = Path(results_dir) / model_name
    prefix = args.checkpoint.stem
    save_evaluation_report(result, out_dir, prefix=prefix)
    save_evaluation_plots(result, out_dir, prefix=prefix)
    print(f"Reports and plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
