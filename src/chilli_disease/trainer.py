"""Two-stage transfer learning trainer and hyperparameter search."""

from __future__ import annotations

import itertools
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from chilli_disease.config import ExperimentConfig
from chilli_disease.models import build_model, normalize_model_name, set_backbone_trainable
from chilli_disease.utils import load_checkpoint, save_checkpoint


@dataclass
class StageHistory:
    """Per-epoch training and validation metrics for one training stage."""

    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_val_acc: float = 0.0
    elapsed_seconds: float = 0.0


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    amp_enabled = use_amp and device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader yielded 0 samples.")

    return total_loss / total_samples, total_correct / total_samples


def run_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    weight_decay: float = 0.0,
    use_amp: bool = True,
    checkpoint_path: str | Path | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> StageHistory:
    """Train a model for `epochs`, tracking metrics and saving best val checkpoint."""
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found in model.")

    optimizer = Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = StageHistory()
    best_state = deepcopy(model.state_dict())
    start = time.perf_counter()

    for _epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, amp_enabled
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, device, optimizer=None, use_amp=amp_enabled
        )

        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        if val_acc >= history.best_val_acc:
            history.best_val_acc = val_acc
            best_state = deepcopy(model.state_dict())
            if checkpoint_path is not None:
                save_checkpoint(model, checkpoint_path, metadata=checkpoint_metadata)

    model.load_state_dict(best_state)
    history.elapsed_seconds = time.perf_counter() - start
    return history


def train_two_stage(
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    model_name: str | None = None,
    num_classes: int | None = None,
    checkpoint_prefix: str | None = None,
) -> tuple[nn.Module, dict[str, StageHistory], Path]:
    """Execute Stage-1 (head-only) and Stage-2 (full-network) transfer learning."""
    canonical = normalize_model_name(model_name or cfg.training.model_name)
    n_classes = num_classes or len(cfg.data.classes)
    prefix = checkpoint_prefix or f"{canonical}_baseline"

    ckpt_dir = Path(cfg.output.checkpoint_dir) / canonical
    stage1_path = ckpt_dir / f"{prefix}_stage1_best.pth"
    stage2_path = ckpt_dir / f"{prefix}_best.pth"

    model = build_model(
        model_name=canonical,
        num_classes=n_classes,
        pretrained=cfg.training.pretrained,
        dropout=cfg.training.dropout,
        hidden_units=cfg.training.hidden_units,
        freeze_backbone=True,
    ).to(device)

    meta = {
        "model_name": canonical,
        "num_classes": n_classes,
        "classes": list(cfg.data.classes),
        "dropout": cfg.training.dropout,
        "hidden_units": cfg.training.hidden_units,
    }

    hist1 = run_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.training.stage1.epochs,
        lr=cfg.training.stage1.lr,
        weight_decay=cfg.training.stage1.weight_decay,
        device=device,
        use_amp=cfg.training.use_amp,
        checkpoint_path=stage1_path,
        checkpoint_metadata={**meta, "stage": 1},
    )

    load_checkpoint(model, stage1_path, device=device)
    set_backbone_trainable(model, canonical, trainable=True)

    hist2 = run_stage(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.training.stage2.epochs,
        lr=cfg.training.stage2.lr,
        weight_decay=cfg.training.stage2.weight_decay,
        device=device,
        use_amp=cfg.training.use_amp,
        checkpoint_path=stage2_path,
        checkpoint_metadata={**meta, "stage": 2},
    )

    return model, {"stage1": hist1, "stage2": hist2}, stage2_path


def run_hpt_search(
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    model_name: str | None = None,
    num_classes: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    """Grid-search Stage-1 classifier hyperparameters, then fine-tune the best config."""
    canonical = normalize_model_name(model_name or cfg.training.model_name)
    n_classes = num_classes or len(cfg.data.classes)
    ckpt_dir = Path(cfg.output.checkpoint_dir) / canonical
    hpt_stage1_path = ckpt_dir / f"{canonical}_hpt_stage1_best.pth"
    hpt_stage2_path = ckpt_dir / f"{canonical}_hpt_best.pth"

    trials: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    grid = itertools.product(
        cfg.hpt.lr_choices,
        cfg.hpt.dropout_choices,
        cfg.hpt.hidden_units_choices,
    )

    for lr, dropout, units in grid:
        model = build_model(
            model_name=canonical,
            num_classes=n_classes,
            pretrained=cfg.training.pretrained,
            dropout=dropout,
            hidden_units=units,
            freeze_backbone=True,
        ).to(device)

        hist = run_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=cfg.hpt.stage1_epochs,
            lr=lr,
            device=device,
            use_amp=cfg.training.use_amp,
        )

        record = {
            "lr": lr,
            "dropout": dropout,
            "hidden_units": units,
            "best_val_acc": hist.best_val_acc,
        }
        trials.append(record)

        if best_trial is None or hist.best_val_acc > best_trial["best_val_acc"]:
            best_trial = record
            best_state = deepcopy(model.state_dict())

    assert best_trial is not None and best_state is not None

    best_meta = {
        "model_name": canonical,
        "num_classes": n_classes,
        "classes": list(cfg.data.classes),
        "dropout": best_trial["dropout"],
        "hidden_units": best_trial["hidden_units"],
        "stage1_lr": best_trial["lr"],
    }

    best_model = build_model(
        model_name=canonical,
        num_classes=n_classes,
        pretrained=False,
        dropout=best_trial["dropout"],
        hidden_units=best_trial["hidden_units"],
        freeze_backbone=False,
    ).to(device)
    best_model.load_state_dict(best_state)
    save_checkpoint(best_model, hpt_stage1_path, metadata={**best_meta, "stage": 1})

    set_backbone_trainable(best_model, canonical, trainable=True)
    hist_stage2 = run_stage(
        model=best_model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.hpt.stage2_epochs,
        lr=cfg.hpt.stage2_lr,
        device=device,
        use_amp=cfg.training.use_amp,
        checkpoint_path=hpt_stage2_path,
        checkpoint_metadata={**best_meta, "stage": 2},
    )

    best_trial["stage2_val_acc"] = hist_stage2.best_val_acc
    return best_trial, trials, hpt_stage2_path
