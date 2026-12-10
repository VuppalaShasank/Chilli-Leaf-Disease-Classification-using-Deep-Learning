"""Tests for model construction, freezing/unfreezing, and checkpoint roundtrips."""

from pathlib import Path

import pytest
import torch

from chilli_disease.models import (
    SUPPORTED_MODELS,
    build_model,
    normalize_model_name,
    set_backbone_trainable,
)
from chilli_disease.utils import count_parameters, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("hidden_units", [None, 128])
def test_supported_models_forward_and_freeze(
    model_name: str, hidden_units: int | None
) -> None:
    model = build_model(
        model_name=model_name,
        num_classes=6,
        pretrained=False,
        dropout=0.3,
        hidden_units=hidden_units,
        freeze_backbone=True,
    )
    trainable_frozen, total = count_parameters(model)
    assert 0 < trainable_frozen < total

    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 6)

    set_backbone_trainable(model, model_name, trainable=True)
    trainable_unfrozen, _ = count_parameters(model)
    assert trainable_unfrozen == total


def test_model_aliases_and_invalid_name() -> None:
    assert normalize_model_name("ResNet-50") == "resnet50"
    assert normalize_model_name("MobileNetV2") == "mobilenet_v2"
    with pytest.raises(ValueError, match="Unsupported model"):
        normalize_model_name("unknown_net")


def test_checkpoint_roundtrip_wrapped_and_raw(tmp_path: Path) -> None:
    model = build_model("mobilenet_v2", num_classes=6, pretrained=False)
    wrapped_path = tmp_path / "wrapped.pth"
    save_checkpoint(model, wrapped_path, metadata={"model_name": "mobilenet_v2"})

    model2 = build_model("mobilenet_v2", num_classes=6, pretrained=False)
    meta = load_checkpoint(model2, wrapped_path)
    assert meta["model_name"] == "mobilenet_v2"

    raw_path = tmp_path / "raw.pth"
    torch.save(model.state_dict(), raw_path)
    meta_raw = load_checkpoint(model2, raw_path)
    assert meta_raw == {}
