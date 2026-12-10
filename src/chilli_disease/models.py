"""Unified CNN model factory and backbone freeze/unfreeze helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch.nn as nn
from torchvision import models


@dataclass(frozen=True)
class ModelSpec:
    """Architecture metadata for building and adapting a torchvision backbone."""

    builder: Callable[..., nn.Module]
    weights: Any
    head_attr: str
    needs_flatten: bool = False


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet50": ModelSpec(
        builder=models.resnet50,
        weights=models.ResNet50_Weights.IMAGENET1K_V1,
        head_attr="fc",
    ),
    "densenet121": ModelSpec(
        builder=models.densenet121,
        weights=models.DenseNet121_Weights.IMAGENET1K_V1,
        head_attr="classifier",
    ),
    "efficientnet_b4": ModelSpec(
        builder=models.efficientnet_b4,
        weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1,
        head_attr="classifier",
    ),
    "mobilenet_v2": ModelSpec(
        builder=models.mobilenet_v2,
        weights=models.MobileNet_V2_Weights.IMAGENET1K_V1,
        head_attr="classifier",
    ),
    "convnext_tiny": ModelSpec(
        builder=models.convnext_tiny,
        weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        head_attr="classifier",
        needs_flatten=True,
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "resnet-50": "resnet50",
    "densenet-121": "densenet121",
    "efficientnet-b4": "efficientnet_b4",
    "mobilenetv2": "mobilenet_v2",
    "convnext-tiny": "convnext_tiny",
}

SUPPORTED_MODELS: tuple[str, ...] = tuple(MODEL_SPECS.keys())


def normalize_model_name(name: str) -> str:
    """Resolve canonical model key from user input or alias."""
    key = name.strip().lower()
    canonical = MODEL_ALIASES.get(key, key)
    if canonical not in MODEL_SPECS:
        raise ValueError(
            f"Unsupported model '{name}'. Choose from: {', '.join(SUPPORTED_MODELS)}"
        )
    return canonical


def _get_in_features(head: nn.Module) -> int:
    """Extract input feature dimension from a torchvision classifier head."""
    if isinstance(head, nn.Linear):
        return head.in_features
    if isinstance(head, nn.Sequential):
        for layer in reversed(list(head.children())):
            if isinstance(layer, nn.Linear):
                return layer.in_features
    raise ValueError(f"Unable to determine in_features from head: {type(head)}")


def build_classifier_head(
    in_features: int,
    num_classes: int,
    dropout: float = 0.3,
    hidden_units: int | None = None,
    needs_flatten: bool = False,
) -> nn.Sequential:
    """Construct either the baseline linear head or the 2-layer HPT classifier head."""
    layers: list[nn.Module] = []
    if needs_flatten:
        layers.append(nn.Flatten())

    if hidden_units is not None:
        layers.extend(
            [
                nn.Linear(in_features, hidden_units),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_units, num_classes),
            ]
        )
    else:
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_features, num_classes))

    return nn.Sequential(*layers)


def build_model(
    model_name: str,
    num_classes: int = 6,
    pretrained: bool = True,
    dropout: float = 0.3,
    hidden_units: int | None = None,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a supported CNN with a custom classification head."""
    canonical = normalize_model_name(model_name)
    spec = MODEL_SPECS[canonical]
    weights = spec.weights if pretrained else None
    model = spec.builder(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    current_head = getattr(model, spec.head_attr)
    in_features = _get_in_features(current_head)
    new_head = build_classifier_head(
        in_features=in_features,
        num_classes=num_classes,
        dropout=dropout,
        hidden_units=hidden_units,
        needs_flatten=spec.needs_flatten,
    )
    setattr(model, spec.head_attr, new_head)
    return model


def set_backbone_trainable(
    model: nn.Module,
    model_name: str,
    trainable: bool,
) -> None:
    """Freeze or unfreeze backbone layers while keeping the classifier head trainable."""
    canonical = normalize_model_name(model_name)
    spec = MODEL_SPECS[canonical]

    for param in model.parameters():
        param.requires_grad = trainable

    head = getattr(model, spec.head_attr)
    for param in head.parameters():
        param.requires_grad = True
