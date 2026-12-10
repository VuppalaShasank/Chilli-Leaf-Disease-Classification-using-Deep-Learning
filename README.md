# 🌶️ Chilli Leaf Disease Classification Using Deep Learning

A unified multi-model deep learning benchmark and reproducible PyTorch pipeline for automated multi-class classification of chilli leaf diseases across **6 disease categories**, comparing five ImageNet-pretrained CNN architectures under identical data splits, preprocessing, and two-stage transfer learning protocols.

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Models](#-models-benchmarked) • [Methodology](#-methodology-overview) • [Repository Structure](#-repository-structure) • [Dataset](#-dataset) • [Quickstart](#-quickstart) • [Tests](#-running-tests) • [Author](#-author)

---

## 🧠 Models Benchmarked

| Architecture | Approx. Params | Baseline Test Acc (%) | HPT Test Acc (%) | System Design | Notebook |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **DenseNet-121** | ~8.0M | **99.61%** | 99.17% | [Flowchart](docs/assets/flowcharts/densenet121_system_design.png) | [densenet121.ipynb](notebooks/densenet121.ipynb) |
| **EfficientNet-B4** | ~19.0M | **99.61%** | 99.50% | [Flowchart](docs/assets/flowcharts/efficientnet_b4_system_design.png) | [efficientnet_b4.ipynb](notebooks/efficientnet_b4.ipynb) |
| **ResNet-50** | ~25.6M | 99.56% | 99.39% | [Flowchart](docs/assets/flowcharts/resnet50_system_design.png) | [resnet50.ipynb](notebooks/resnet50.ipynb) ([Outputs](docs/models/resnet50.md)) |
| **MobileNetV2** | ~3.4M | 99.44% | 98.67% | [Flowchart](docs/assets/flowcharts/mobilenet_v2_system_design.png) | [mobilenetv2.ipynb](notebooks/mobilenetv2.ipynb) |
| **ConvNeXt-Tiny** | ~28.6M | 99.33% | 99.44% | [Flowchart](docs/assets/flowcharts/convnext_tiny_system_design.png) | [convnext_tiny.ipynb](notebooks/convnext_tiny.ipynb) |

See [docs/system_design.md](docs/system_design.md) for all architecture flowcharts, [docs/models/resnet50.md](docs/models/resnet50.md) for ResNet-50 notebook output plots, and [docs/benchmark_results.md](docs/benchmark_results.md) / [results/benchmark_summary.csv](results/benchmark_summary.csv) for full Macro F1, Weighted F1, ROC-AUC, and PR-AUC comparisons.

### System Architecture Diagrams (All 5 Models)

| DenseNet-121 | EfficientNet-B4 |
| :---: | :---: |
| ![DenseNet-121 System Design](docs/assets/flowcharts/densenet121_system_design.png) | ![EfficientNet-B4 System Design](docs/assets/flowcharts/efficientnet_b4_system_design.png) |

| MobileNetV2 | ConvNeXt-Tiny |
| :---: | :---: |
| ![MobileNetV2 System Design](docs/assets/flowcharts/mobilenet_v2_system_design.png) | ![ConvNeXt-Tiny System Design](docs/assets/flowcharts/convnext_tiny_system_design.png) |

| ResNet-50 |
| :---: |
| ![ResNet-50 System Design](docs/assets/flowcharts/resnet50_system_design.png) |

### ResNet-50 Notebook Outputs

| Baseline Confusion Matrix | Baseline ROC Curve | Baseline vs. Tuned Comparison |
| :---: | :---: | :---: |
| ![ResNet-50 Confusion Matrix](docs/assets/outputs/resnet50/baseline_confusion_matrix.png) | ![ResNet-50 ROC Curve](docs/assets/outputs/resnet50/baseline_roc_curve.png) | ![ResNet-50 Baseline vs Tuned](docs/assets/outputs/resnet50/baseline_vs_tuned_comparison.png) |

Full set of 9 ResNet-50 notebook figures (including dataset distribution, per-class accuracy, PR curve, and HPT plots): [docs/models/resnet50.md](docs/models/resnet50.md).

### Key Benchmark Insights
- **Highest Test Accuracy**: Baseline **DenseNet-121** and **EfficientNet-B4** tied at **99.61%** test accuracy (`0.9961` Macro F1).
- **Best Edge / Lightweight Model**: **MobileNetV2** achieved **99.44%** test accuracy with only **~3.4M parameters**.
- **Hyperparameter Tuning (HPT)**: Improved **ConvNeXt-Tiny** (`99.33%` → `99.44%`), while the remaining four models were already near-saturated with the baseline classification head.

---

## ⚙️ Methodology Overview

1. **Preprocessing**: Resize to `224 × 224` and normalize with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), with training-only horizontal flips, `±8°` rotation, and color jitter.
2. **Stage 1 — Classifier Head Adaptation (5 epochs)**: Backbone weights frozen; only the custom 6-class head is trained (`Adam`, `lr=1e-3`).
3. **Stage 2 — End-to-End Fine-Tuning (10 epochs)**: Loads best Stage-1 weights, unfreezes all layers, and fine-tunes with `Adam` (`lr=1e-4`), Cross-Entropy loss, and AMP (when CUDA is available).
4. **Hyperparameter Tuning (Optional `--hpt`)**: Searches a two-layer MLP head (`Linear -> ReLU -> Dropout -> Linear`) over learning rate, dropout, and hidden units before Stage-2 fine-tuning.

See [docs/methodology.md](docs/methodology.md) for full details.

---

## 📂 Repository Structure

```text
Chilli-Leaf-Disease-Classification-using-Deep-Learning-main/
├── configs/
│   └── default.yaml              # Unified dataset, training, and HPT configuration
├── data/
│   └── README.md                 # Dataset layout and split instructions
├── checkpoints/
│   └── README.md                 # Checkpoint naming conventions (ignored by git)
├── docs/
│   ├── assets/
│   │   ├── flowcharts/           # Programmatic system design diagrams (5 models)
│   │   └── outputs/resnet50/     # Extracted ResNet-50 notebook evaluation plots
│   ├── models/
│   │   └── resnet50.md           # ResNet-50 architecture & notebook plots showcase
│   ├── benchmark_results.md      # Detailed multi-model benchmark analysis
│   ├── methodology.md            # Two-stage transfer learning & HPT protocol
│   └── system_design.md          # Gallery of all 5 model flowcharts
├── notebooks/
│   ├── convnext_tiny.ipynb
│   ├── densenet121.ipynb
│   ├── efficientnet_b4.ipynb
│   ├── mobilenetv2.ipynb
│   └── resnet50.ipynb
├── results/
│   ├── benchmark_summary.csv     # Recorded test metrics across all 5 architectures
│   └── README.md
├── scripts/
│   ├── compare_models.py         # Print & plot multi-model benchmark comparisons
│   ├── evaluate.py               # Evaluate a checkpoint on the held-out test set
│   ├── generate_flowcharts.py    # Generate system design flowcharts for all 5 models
│   ├── predict.py                # Single-image or batch directory inference
│   ├── split_dataset.py          # Stratified 70/15/15 train/val/test dataset splitter
│   └── train.py                  # Unified 2-stage training (+ optional --hpt) CLI
├── src/
│   └── chilli_disease/
│       ├── __init__.py
│       ├── config.py             # Config dataclasses & YAML loader
│       ├── data.py               # Stratified splitting, transforms, ImageFolder loaders
│       ├── evaluator.py          # Metrics, confusion matrix, ROC & PR curve plotting
│       ├── inference.py          # Prediction utilities
│       ├── models.py             # Unified model factory & backbone freeze helpers
│       ├── trainer.py            # Two-stage transfer learning & HPT grid search
│       └── utils.py              # Reproducibility seeds, device resolution, checkpoint I/O
├── tests/                        # Pytest unit and end-to-end smoke tests
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Dataset**: Chili Leaf Disease Augmented Dataset (~12,000 images, ~2,000 per class)
- **Classes (6)**:
  1. `Bacterial Spot`
  2. `Cercospora Leaf Spot`
  3. `Curl Virus`
  4. `Healthy Leaf`
  5. `Nutrition Deficiency`
  6. `White spot`
- **Partitioning**: Stratified **70% Train / 15% Validation / 15% Test** (`seed=42`)

Place class folders inside `data/raw/` as described in [data/README.md](data/README.md).

### Dataset Class Distribution

| Class Distribution (Bar Chart) | Class Proportion (Pie Chart) |
| :---: | :---: |
| ![Class Distribution Bar Chart](docs/assets/outputs/resnet50/class_distribution_bar.png) | ![Class Distribution Pie Chart](docs/assets/outputs/resnet50/class_distribution_pie.png) |

---

## 🚀 Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
# Optional editable install of the package:
pip install -e .[dev]
```

### 2. Split the Dataset (70 / 15 / 15)

```bash
python scripts/split_dataset.py --raw-dir data/raw --split-dir data/splits --seed 42
```

### 3. Train a Model (Two-Stage Transfer Learning)

```bash
python scripts/train.py --model efficientnet_b4 --config configs/default.yaml
```

Run Stage-1 hyperparameter tuning followed by Stage-2 fine-tuning:

```bash
python scripts/train.py --model convnext_tiny --hpt
```

Supported `--model` values: `convnext_tiny`, `densenet121`, `efficientnet_b4`, `mobilenet_v2`, `resnet50`.

### 4. Evaluate on Test Set

```bash
python scripts/evaluate.py \
  --model efficientnet_b4 \
  --checkpoint checkpoints/efficientnet_b4/efficientnet_b4_baseline_best.pth
```

### 5. Run Inference on New Images

```bash
python scripts/predict.py \
  --model mobilenet_v2 \
  --checkpoint checkpoints/mobilenet_v2/mobilenet_v2_baseline_best.pth \
  --input path/to/leaf_image.jpg
```

### 6. Generate Benchmark Comparison Chart

```bash
python scripts/compare_models.py
```

### 7. Regenerate Model System Design Flowcharts

```bash
python scripts/generate_flowcharts.py
```

---

## 🧪 Running Tests

```bash
pytest
# or explicitly via module:
python -m pytest
```

The test suite (`26` tests) covers configuration validation, stratified dataset splitting, all 5 CNN architectures (baseline and HPT heads), checkpoint roundtrips, end-to-end training/evaluation/inference smoke tests, and CLI scripts.

---

## 👤 Author

- **Vuppala Shasank** — B.Tech CSE (AI), Amrita Vishwa Vidyapeetham | [GitHub](https://github.com/VuppalaShasank)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
