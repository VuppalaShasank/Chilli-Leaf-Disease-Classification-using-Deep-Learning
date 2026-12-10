"""Tests for CLI entrypoints and benchmark comparison script."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "script",
    [
        "scripts/split_dataset.py",
        "scripts/train.py",
        "scripts/evaluate.py",
        "scripts/predict.py",
        "scripts/compare_models.py",
        "scripts/generate_flowcharts.py",
    ],
)
def test_cli_help_exits_zero(script: str) -> None:
    proc = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout.lower()


def test_generate_flowcharts_creates_five_pngs(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/generate_flowcharts.py",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    expected = [
        "resnet50_system_design.png",
        "densenet121_system_design.png",
        "efficientnet_b4_system_design.png",
        "mobilenet_v2_system_design.png",
        "convnext_tiny_system_design.png",
    ]
    for name in expected:
        assert (tmp_path / name).exists()


def test_compare_models_generates_chart(tmp_path: Path) -> None:
    out_chart = tmp_path / "comparison.png"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/compare_models.py",
            "--csv",
            "results/benchmark_summary.csv",
            "--out",
            str(out_chart),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "DenseNet-121" in proc.stdout
    assert out_chart.exists()
