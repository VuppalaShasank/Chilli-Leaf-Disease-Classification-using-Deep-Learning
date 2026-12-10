"""Single-image and batch-directory inference helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from chilli_disease.config import DEFAULT_CLASSES
from chilli_disease.data import IMAGE_EXTENSIONS, build_transforms


@dataclass(frozen=True)
class Prediction:
    """Predicted disease class and top-k probabilities for one image."""

    image_path: Path
    predicted_class: str
    confidence: float
    top_k: list[tuple[str, float]]


def predict_image(
    model: nn.Module,
    image_path: str | Path,
    classes: tuple[str, ...] | list[str] = DEFAULT_CLASSES,
    device: torch.device | str = "cpu",
    img_size: int = 224,
    top_k: int = 3,
) -> Prediction:
    """Predict the disease category for a single leaf image."""
    img_p = Path(image_path)
    if not img_p.is_file():
        raise FileNotFoundError(f"Image file not found: {img_p}")

    class_list = list(classes)
    _, eval_tf = build_transforms(img_size=img_size)
    with Image.open(img_p) as img:
        tensor = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)

    k = min(top_k, len(class_list))
    top_probs, top_indices = torch.topk(probs, k=k)
    top_pairs = [
        (class_list[idx.item()], float(prob.item()))
        for prob, idx in zip(top_probs, top_indices)
    ]

    return Prediction(
        image_path=img_p,
        predicted_class=top_pairs[0][0],
        confidence=top_pairs[0][1],
        top_k=top_pairs,
    )


def predict_directory(
    model: nn.Module,
    input_dir: str | Path,
    classes: tuple[str, ...] | list[str] = DEFAULT_CLASSES,
    device: torch.device | str = "cpu",
    img_size: int = 224,
    top_k: int = 3,
) -> list[Prediction]:
    """Run inference over all image files inside `input_dir`."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {root}")

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return [
        predict_image(
            model=model,
            image_path=f,
            classes=classes,
            device=device,
            img_size=img_size,
            top_k=top_k,
        )
        for f in files
    ]
