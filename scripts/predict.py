"""CLI for single-image or directory inference on chilli leaf images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chilli_disease.config import load_config  # noqa: E402
from chilli_disease.inference import predict_directory, predict_image  # noqa: E402
from chilli_disease.models import SUPPORTED_MODELS, build_model, normalize_model_name  # noqa: E402
from chilli_disease.utils import get_device, load_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict chilli leaf disease from image(s).")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder.")
    parser.add_argument("--hidden-units", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)
    model_name = normalize_model_name(args.model)
    device = get_device(args.device)

    model = build_model(
        model_name=model_name,
        num_classes=len(cfg.data.classes),
        pretrained=False,
        dropout=args.dropout,
        hidden_units=args.hidden_units,
    ).to(device)
    meta = load_checkpoint(model, args.checkpoint, device=device)
    classes = meta.get("classes", cfg.data.classes)

    if args.input.is_dir():
        preds = predict_directory(
            model, args.input, classes=classes, device=device, img_size=cfg.data.img_size, top_k=args.top_k
        )
    else:
        preds = [
            predict_image(
                model, args.input, classes=classes, device=device, img_size=cfg.data.img_size, top_k=args.top_k
            )
        ]

    if args.json:
        payload = [
            {
                "image": str(p.image_path),
                "predicted_class": p.predicted_class,
                "confidence": round(p.confidence, 4),
                "top_k": [(cls, round(prob, 4)) for cls, prob in p.top_k],
            }
            for p in preds
        ]
        print(json.dumps(payload, indent=2))
    else:
        for p in preds:
            print(f"{p.image_path.name} -> {p.predicted_class} ({p.confidence * 100:.2f}%)")


if __name__ == "__main__":
    main()
