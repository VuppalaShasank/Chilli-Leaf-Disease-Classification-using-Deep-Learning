"""CLI to summarize and visualize multi-model benchmark results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def generate_comparison_chart(csv_path: Path, output_path: Path) -> Path:
    """Create a grouped bar chart comparing Baseline vs HPT Test Accuracy."""
    df = pd.read_csv(csv_path)
    pivoted = df.pivot(index="model", columns="variant", values="test_accuracy_pct")

    ax = pivoted.plot(kind="bar", figsize=(9, 5), ylim=(97.5, 100.2), rot=20)
    ax.set_title("Chilli Leaf Disease Classification — Baseline vs HPT Test Accuracy")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlabel("Model Architecture")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print and plot model benchmark comparisons.")
    parser.add_argument(
        "--csv", type=Path, default=Path("results/benchmark_summary.csv"), help="Benchmark CSV."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/model_comparison.png"),
        help="Output chart path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv)
    print(df.to_string(index=False))
    chart = generate_comparison_chart(args.csv, args.out)
    print(f"\nSaved comparison chart to: {chart}")


if __name__ == "__main__":
    main()
