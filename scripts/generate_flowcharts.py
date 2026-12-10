"""Generate clean, publication-style system design flowcharts for all five models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


@dataclass(frozen=True)
class ModelFlowchartSpec:
    """Architectural details rendered into a model's system design flowchart."""

    key: str
    display_name: str
    params_text: str
    test_acc_text: str
    stem_label: str
    stages: tuple[tuple[str, str], ...]
    mechanism_note: str
    pool_feature_dim: int
    hpt_units: int


SPECS: tuple[ModelFlowchartSpec, ...] = (
    ModelFlowchartSpec(
        key="resnet50",
        display_name="ResNet-50",
        params_text="~25.6M params (12.3k Stage-1 trainable)",
        test_acc_text="Baseline: 99.56% | HPT: 99.39%",
        stem_label="Conv 7x7 (64, s=2) -> BN -> ReLU -> MaxPool 3x3",
        stages=(
            ("Stage 1: 3x Bottleneck", "1x1 -> 3x3 -> 1x1 | 256-d (+ residual skip)"),
            ("Stage 2: 4x Bottleneck", "1x1 -> 3x3 -> 1x1 | 512-d (+ residual skip)"),
            ("Stage 3: 6x Bottleneck", "1x1 -> 3x3 -> 1x1 | 1024-d (+ residual skip)"),
            ("Stage 4: 3x Bottleneck", "1x1 -> 3x3 -> 1x1 | 2048-d (+ residual skip)"),
        ),
        mechanism_note="Identity & projection skip connections (y = F(x) + x) preserve gradient flow.",
        pool_feature_dim=2048,
        hpt_units=512,
    ),
    ModelFlowchartSpec(
        key="densenet121",
        display_name="DenseNet-121",
        params_text="~8.0M params (6.2k Stage-1 trainable)",
        test_acc_text="Baseline: 99.61% | HPT: 99.17%",
        stem_label="Conv 7x7 (64, s=2) -> BN -> ReLU -> MaxPool 3x3",
        stages=(
            ("Dense Block 1 (6x) + Trans. 1", "BN-ReLU-Conv(1x1->3x3) | concat + 2x2 Pool"),
            ("Dense Block 2 (12x) + Trans. 2", "BN-ReLU-Conv(1x1->3x3) | concat + 2x2 Pool"),
            ("Dense Block 3 (24x) + Trans. 3", "BN-ReLU-Conv(1x1->3x3) | concat + 2x2 Pool"),
            ("Dense Block 4 (16x) + Norm", "Feature reuse across all prior layers -> 1024-d"),
        ),
        mechanism_note="Dense channel concatenation (x_l = H_l([x_0, ..., x_{l-1}])) maximizes feature reuse.",
        pool_feature_dim=1024,
        hpt_units=512,
    ),
    ModelFlowchartSpec(
        key="efficientnet_b4",
        display_name="EfficientNet-B4",
        params_text="~19.0M params (10.8k Stage-1 trainable)",
        test_acc_text="Baseline: 99.61% | HPT: 99.50%",
        stem_label="Stem Conv 3x3 (48, s=2) -> BN -> SiLU",
        stages=(
            ("Stages 2-3: MBConv1 & MBConv6", "k3x3 Depthwise Sep. + SE Attention (24 -> 56-d)"),
            ("Stages 4-5: MBConv6 Blocks", "k5x5 / k3x3 Inverted Bottleneck + SE (112 -> 160-d)"),
            ("Stages 6-7: MBConv6 Blocks", "k5x5 / k3x3 Compound-Scaled Blocks (272 -> 448-d)"),
            ("Head Conv 1x1 + SiLU", "Channel projection to 1792-d feature map"),
        ),
        mechanism_note="Compound scaling (depth/width/res) + Squeeze-and-Excitation channel attention.",
        pool_feature_dim=1792,
        hpt_units=512,
    ),
    ModelFlowchartSpec(
        key="mobilenet_v2",
        display_name="MobileNetV2",
        params_text="~3.4M params (7.7k Stage-1 trainable)",
        test_acc_text="Baseline: 99.44% | HPT: 98.67%",
        stem_label="Stem Conv 3x3 (32, s=2) -> BN -> ReLU6",
        stages=(
            ("Bottlenecks 1-3 (t=1,6)", "Expand 1x1 -> DWConv 3x3 -> Linear 1x1 (16 -> 32-d)"),
            ("Bottlenecks 4-6 (t=6)", "Inverted Residuals w/ Linear Bottlenecks (64 -> 96-d)"),
            ("Bottleneck 7 (t=6)", "High-level lightweight feature extraction (160 -> 320-d)"),
            ("Pointwise Conv 1x1 + ReLU6", "Projection to 1280-d compact representation"),
        ),
        mechanism_note="Depthwise separable convolutions + inverted residuals enable fast edge inference.",
        pool_feature_dim=1280,
        hpt_units=256,
    ),
    ModelFlowchartSpec(
        key="convnext_tiny",
        display_name="ConvNeXt-Tiny",
        params_text="~28.6M params (4.6k Stage-1 trainable)",
        test_acc_text="Baseline: 99.33% | HPT: 99.44%",
        stem_label="Patchify Stem: Conv 4x4 (96, s=4) -> LayerNorm",
        stages=(
            ("Stage 1: 3x ConvNeXt Block", "DWConv 7x7 -> LayerNorm -> 1x1 MLP (GELU) | 96-d"),
            ("Stage 2: Downsample + 3x Block", "2x2 Conv s=2 -> 3x ConvNeXt Blocks | 192-d"),
            ("Stage 3: Downsample + 9x Block", "2x2 Conv s=2 -> 9x ConvNeXt Blocks | 384-d"),
            ("Stage 4: Downsample + 3x Block", "2x2 Conv s=2 -> 3x ConvNeXt Blocks | 768-d"),
        ),
        mechanism_note="7x7 depthwise kernels, LayerNorm, and GELU modernize ConvNets with ViT-like receptive fields.",
        pool_feature_dim=768,
        hpt_units=512,
    ),
)

PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "line": "#334155",
    "input_fill": "#F1F5F9",
    "input_edge": "#475569",
    "prep_fill": "#EFF6FF",
    "prep_edge": "#2563EB",
    "backbone_bg": "#F8FAFC",
    "backbone_edge": "#64748B",
    "stage_fill": "#E0F2FE",
    "stage_edge": "#0284C7",
    "head_fill": "#FEF3C7",
    "head_edge": "#D97706",
    "train_fill": "#F3E8FF",
    "train_edge": "#7C3AED",
    "out_fill": "#DCFCE7",
    "out_edge": "#15803D",
}


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#334155",
    lw: float = 1.3,
    title_size: float = 10.0,
    sub_size: float = 8.4,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["ink"],
            family="DejaVu Sans",
            zorder=4,
        )
        ax.text(
            cx,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=PALETTE["muted"],
            family="DejaVu Sans",
            zorder=4,
        )
    else:
        ax.text(
            cx,
            y + h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=PALETTE["ink"],
            family="DejaVu Sans",
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = PALETTE["line"],
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=12,
        linewidth=1.3,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arrow)


def render_flowchart(spec: ModelFlowchartSpec, out_path: Path) -> Path:
    """Render a clean engineering system design flowchart PNG for one model."""
    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=200)
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header
    ax.text(
        0.50,
        0.962,
        f"{spec.display_name} — System Design & Transfer Learning Pipeline",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["ink"],
        family="DejaVu Sans",
    )
    ax.text(
        0.50,
        0.928,
        f"Chilli Leaf Disease Classification (6 Classes)  |  {spec.params_text}  |  {spec.test_acc_text}",
        ha="center",
        va="center",
        fontsize=9.2,
        color=PALETTE["muted"],
        family="DejaVu Sans",
    )

    # Left column: Data Input -> Preprocessing -> Two-Stage Training Schedule
    lx, lw = 0.035, 0.295
    _draw_box(
        ax,
        lx,
        0.765,
        lw,
        0.115,
        "1. Input Leaf Image",
        "6-Class Dataset (~12k images)\nStratified 70 / 15 / 15 Split",
        facecolor=PALETTE["input_fill"],
        edgecolor=PALETTE["input_edge"],
        title_size=9.5,
        sub_size=7.9,
    )
    _draw_box(
        ax,
        lx,
        0.595,
        lw,
        0.115,
        "2. Preprocessing & Augmentation",
        "Resize 224x224x3 | ImageNet Norm\nTrain: H-Flip, +/-8 deg Rot, ColorJitter",
        facecolor=PALETTE["prep_fill"],
        edgecolor=PALETTE["prep_edge"],
        title_size=9.1,
        sub_size=7.7,
    )
    _draw_arrow(ax, lx + lw / 2, 0.765, lx + lw / 2, 0.710)

    # Two-stage protocol box on bottom-left
    _draw_box(
        ax,
        lx,
        0.215,
        lw,
        0.315,
        "",
        "",
        facecolor=PALETTE["train_fill"],
        edgecolor=PALETTE["train_edge"],
    )
    ax.text(
        lx + lw / 2,
        0.503,
        "Two-Stage Transfer Learning",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["ink"],
        family="DejaVu Sans",
        zorder=4,
    )
    ax.text(
        lx + 0.014,
        0.432,
        "Stage 1 — Head Adaptation (5 epochs)\n"
        "• Freeze ImageNet backbone weights\n"
        "• Train classifier head only (Adam, lr=1e-3)\n"
        "• Save best val_acc checkpoint",
        ha="left",
        va="center",
        fontsize=7.8,
        color=PALETTE["ink"],
        family="DejaVu Sans",
        zorder=4,
    )
    ax.text(
        lx + 0.014,
        0.295,
        "Stage 2 — End-to-End Fine-Tuning (10 ep)\n"
        "• Load Stage-1 best & unfreeze all layers\n"
        "• CrossEntropy + Adam (lr=1e-4, AMP)\n"
        "• Select final model by validation acc",
        ha="left",
        va="center",
        fontsize=7.8,
        color=PALETTE["ink"],
        family="DejaVu Sans",
        zorder=4,
    )

    # Center-right column: Backbone Container
    bx, bw = 0.375, 0.59
    backbone_container = FancyBboxPatch(
        (bx, 0.345),
        bw,
        0.545,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=PALETTE["backbone_bg"],
        edgecolor=PALETTE["backbone_edge"],
        linewidth=1.3,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(backbone_container)
    ax.text(
        bx + bw / 2,
        0.873,
        f"3. {spec.display_name} Pretrained Feature Extractor (ImageNet-1K)",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=PALETTE["ink"],
        family="DejaVu Sans",
        zorder=2,
    )
    ax.text(
        bx + bw / 2,
        0.847,
        spec.mechanism_note,
        ha="center",
        va="center",
        fontsize=7.6,
        style="italic",
        color=PALETTE["muted"],
        family="DejaVu Sans",
        zorder=2,
    )

    # Arrow from Preprocessing to Stem
    sx, sw = bx + 0.02, bw - 0.04
    _draw_arrow(ax, lx + lw + 0.005, 0.652, sx, 0.785)

    # Stem box
    _draw_box(
        ax,
        sx,
        0.745,
        sw,
        0.076,
        "Stem / Input Block",
        spec.stem_label,
        facecolor=PALETTE["prep_fill"],
        edgecolor=PALETTE["prep_edge"],
        title_size=9.3,
        sub_size=8.0,
    )

    # Four architectural stages
    y_positions = [0.647, 0.553, 0.459, 0.365]
    sh = 0.070
    _draw_arrow(ax, sx + sw / 2, 0.745, sx + sw / 2, y_positions[0] + sh)

    for idx, ((st_title, st_sub), sy) in enumerate(zip(spec.stages, y_positions)):
        _draw_box(
            ax,
            sx,
            sy,
            sw,
            sh,
            st_title,
            st_sub,
            facecolor=PALETTE["stage_fill"],
            edgecolor=PALETTE["stage_edge"],
            title_size=9.2,
            sub_size=7.9,
        )
        if idx < len(y_positions) - 1:
            _draw_arrow(ax, sx + sw / 2, sy, sx + sw / 2, y_positions[idx + 1] + sh)

    # Classifier Head + Output row at bottom
    _draw_box(
        ax,
        bx,
        0.165,
        bw,
        0.125,
        f"4. Global AvgPool ({spec.pool_feature_dim}-d) + Custom Classifier Head",
        f"Baseline: Dropout(0.3) -> Linear({spec.pool_feature_dim}, 6)\n"
        f"HPT: Linear({spec.pool_feature_dim}, {spec.hpt_units}) -> ReLU -> Dropout -> Linear({spec.hpt_units}, 6)",
        facecolor=PALETTE["head_fill"],
        edgecolor=PALETTE["head_edge"],
        title_size=9.5,
        sub_size=8.0,
    )
    _draw_arrow(ax, bx + bw / 2, 0.365, bx + bw / 2, 0.290)

    # Dashed control arrows from Two-Stage Training box to Backbone & Classifier Head
    _draw_arrow(
        ax,
        lx + lw + 0.005,
        0.44,
        bx - 0.005,
        0.44,
        color=PALETTE["train_edge"],
        ls="--",
    )
    _draw_arrow(
        ax,
        lx + lw + 0.005,
        0.265,
        bx - 0.005,
        0.225,
        color=PALETTE["train_edge"],
        ls="--",
    )

    # Output Prediction Box
    _draw_box(
        ax,
        0.04,
        0.035,
        0.92,
        0.088,
        "5. Softmax Prediction & Evaluation (6 Chilli Leaf Disease Categories)",
        "Bacterial Spot  |  Cercospora Leaf Spot  |  Curl Virus  |  Healthy Leaf  |  Nutrition Deficiency  |  White spot\n"
        "Metrics: Test Accuracy, Macro/Weighted F1, Confusion Matrix, ROC-AUC, PR-AUC",
        facecolor=PALETTE["out_fill"],
        edgecolor=PALETTE["out_edge"],
        title_size=9.8,
        sub_size=8.1,
    )
    _draw_arrow(ax, bx + bw / 2, 0.165, bx + bw / 2, 0.123)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def generate_all_flowcharts(output_dir: Path) -> list[Path]:
    """Generate system design flowchart PNGs for all five models."""
    outputs: list[Path] = []
    for spec in SPECS:
        dest = output_dir / f"{spec.key}_system_design.png"
        outputs.append(render_flowchart(spec, dest))
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean system design flowchart diagrams for all 5 CNN models."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/assets/flowcharts"),
        help="Destination folder for PNG flowcharts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_all_flowcharts(args.out_dir)
    for p in paths:
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
