"""Utility helpers for reproducibility, device selection, and checkpoints."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    """Resolve compute device from optional preference or hardware availability."""
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params) for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model state_dict and optional metadata to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"model_state_dict": model.state_dict()}
    if metadata:
        payload["metadata"] = metadata
    torch.save(payload, out_path)
    return out_path


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract a tensor state_dict from either raw state_dict or wrapped checkpoint."""
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model_state"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                return candidate
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Checkpoint does not contain a valid PyTorch state_dict."
    )


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load weights into `model` from a checkpoint file and return metadata if present."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = extract_state_dict(raw)
    model.load_state_dict(state_dict, strict=strict)
    if isinstance(raw, dict) and isinstance(raw.get("metadata"), dict):
        return raw["metadata"]
    return {}
