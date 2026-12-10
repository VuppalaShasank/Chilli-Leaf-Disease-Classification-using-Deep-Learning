"""End-to-end smoke test for split -> train -> evaluate -> predict."""

from pathlib import Path

import torch
from PIL import Image

from chilli_disease.config import ExperimentConfig
from chilli_disease.data import create_dataloaders, split_dataset
from chilli_disease.evaluator import (
    evaluate_model,
    save_evaluation_plots,
    save_evaluation_report,
)
from chilli_disease.inference import predict_directory, predict_image
from chilli_disease.trainer import run_hpt_search, train_two_stage


def _make_dummy_images(root: Path, classes: list[str], per_class: int = 10) -> None:
    for idx, cls in enumerate(classes):
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = Image.new("RGB", (64, 64), color=(idx * 60, (i * 25) % 255, 80))
            img.save(cls_dir / f"sample_{i:02d}.png")


def test_end_to_end_training_eval_and_inference(tmp_path: Path) -> None:
    classes = ["Bacterial Spot", "Healthy Leaf", "White spot"]
    raw_dir = tmp_path / "raw"
    split_dir = tmp_path / "splits"
    _make_dummy_images(raw_dir, classes, per_class=10)

    split_dataset(
        raw_dir=raw_dir,
        split_dir=split_dir,
        classes=classes,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )

    loaders, _ = create_dataloaders(
        split_dir=split_dir,
        img_size=64,
        batch_size=4,
        num_workers=0,
    )

    cfg = ExperimentConfig()
    cfg.data.classes = tuple(classes)
    cfg.training.model_name = "mobilenet_v2"
    cfg.training.pretrained = False
    cfg.training.use_amp = False
    cfg.training.stage1.epochs = 1
    cfg.training.stage2.epochs = 1
    cfg.output.checkpoint_dir = tmp_path / "checkpoints"
    cfg.output.results_dir = tmp_path / "results"

    device = torch.device("cpu")
    model, history, ckpt_path = train_two_stage(
        cfg=cfg,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        num_classes=len(classes),
    )
    assert ckpt_path.exists()
    assert len(history["stage1"].train_loss) == 1
    assert len(history["stage2"].val_acc) == 1

    result = evaluate_model(model, loaders["test"], classes=classes, device=device)
    assert 0.0 <= result.accuracy <= 1.0
    assert result.confusion_matrix.shape == (3, 3)

    json_p, csv_p = save_evaluation_report(result, tmp_path / "reports", prefix="smoke")
    plots = save_evaluation_plots(result, tmp_path / "reports", prefix="smoke")
    assert json_p.exists() and csv_p.exists()
    assert all(p.exists() for p in plots)

    sample_img = next((split_dir / "test" / "Healthy Leaf").iterdir())
    pred = predict_image(model, sample_img, classes=classes, device=device, img_size=64, top_k=2)
    assert pred.predicted_class in classes
    assert len(pred.top_k) == 2

    dir_preds = predict_directory(
        model, split_dir / "test" / "Healthy Leaf", classes=classes, device=device, img_size=64
    )
    assert len(dir_preds) == 2


def test_hpt_search_smoke(tmp_path: Path) -> None:
    classes = ["Bacterial Spot", "Healthy Leaf"]
    raw_dir = tmp_path / "raw"
    split_dir = tmp_path / "splits"
    _make_dummy_images(raw_dir, classes, per_class=10)
    split_dataset(
        raw_dir=raw_dir,
        split_dir=split_dir,
        classes=classes,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )
    loaders, _ = create_dataloaders(split_dir=split_dir, img_size=64, batch_size=4, num_workers=0)

    cfg = ExperimentConfig()
    cfg.data.classes = tuple(classes)
    cfg.training.model_name = "mobilenet_v2"
    cfg.training.pretrained = False
    cfg.training.use_amp = False
    cfg.hpt.stage1_epochs = 1
    cfg.hpt.stage2_epochs = 1
    cfg.hpt.lr_choices = (1e-3,)
    cfg.hpt.dropout_choices = (0.3,)
    cfg.hpt.hidden_units_choices = (64,)
    cfg.output.checkpoint_dir = tmp_path / "checkpoints"

    best_trial, trials, ckpt_path = run_hpt_search(
        cfg=cfg,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=torch.device("cpu"),
        num_classes=len(classes),
    )
    assert len(trials) == 1
    assert best_trial["hidden_units"] == 64
    assert ckpt_path.exists()
