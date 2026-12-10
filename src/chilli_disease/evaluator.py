"""Model evaluation metrics, classification report, and visualization helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class EvaluationResult:
    """Structured classification metrics and raw predictions."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    macro_roc_auc: float
    macro_pr_auc: float
    confusion_matrix: np.ndarray
    classification_report: dict[str, Any]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    classes: list[str]

    def summary_dict(self) -> dict[str, float]:
        return {
            "test_accuracy_pct": round(self.accuracy * 100.0, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "macro_roc_auc": round(self.macro_roc_auc, 4),
            "macro_pr_auc": round(self.macro_pr_auc, 4),
        }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    classes: list[str] | tuple[str, ...],
    device: torch.device,
) -> EvaluationResult:
    """Run inference on `loader` and compute all classification metrics."""
    class_list = list(classes)
    num_classes = len(class_list)
    model.eval()

    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_list,
        output_dict=True,
        zero_division=0,
    )

    roc_aucs: list[float] = []
    pr_aucs: list[float] = []
    for idx in range(num_classes):
        y_bin = (y_true == idx).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, idx])
        roc_aucs.append(float(auc(fpr, tpr)))

        precision, recall, _ = precision_recall_curve(y_bin, y_prob[:, idx])
        pr_aucs.append(float(auc(recall, precision)))

    macro_roc = float(np.mean(roc_aucs)) if roc_aucs else float("nan")
    macro_pr = float(np.mean(pr_aucs)) if pr_aucs else float("nan")

    return EvaluationResult(
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_roc_auc=macro_roc,
        macro_pr_auc=macro_pr,
        confusion_matrix=cm,
        classification_report=report,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        classes=class_list,
    )


def save_evaluation_plots(
    result: EvaluationResult,
    output_dir: str | Path,
    prefix: str = "model",
) -> list[Path]:
    """Save confusion matrix, per-class F1, ROC, and PR curve figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        result.confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=result.classes,
        yticklabels=result.classes,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {prefix}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = out / f"{prefix}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved.append(cm_path)

    # 2. ROC & Precision-Recall curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
    for idx, cls_name in enumerate(result.classes):
        y_bin = (result.y_true == idx).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin, result.y_prob[:, idx])
        ax_roc.plot(fpr, tpr, label=f"{cls_name} ({auc(fpr, tpr):.3f})")

        precision, recall, _ = precision_recall_curve(y_bin, result.y_prob[:, idx])
        ax_pr.plot(recall, precision, label=f"{cls_name} ({auc(recall, precision):.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title(f"ROC Curves — {prefix}")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=8)

    ax_pr.set_title(f"Precision-Recall Curves — {prefix}")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=8)

    plt.tight_layout()
    curves_path = out / f"{prefix}_roc_pr_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    saved.append(curves_path)

    return saved


def save_evaluation_report(
    result: EvaluationResult,
    output_dir: str | Path,
    prefix: str = "model",
) -> tuple[Path, Path]:
    """Persist summary metrics JSON and per-class report CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{prefix}_metrics.json"
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(result.summary_dict(), fp, indent=2)

    csv_path = out / f"{prefix}_classification_report.csv"
    pd.DataFrame(result.classification_report).transpose().to_csv(csv_path)
    return json_path, csv_path
