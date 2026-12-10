# ResNet-50 — Architecture & Notebook Evaluation Outputs

Source notebook: [notebooks/resnet50.ipynb](../../notebooks/resnet50.ipynb)

## System Design Flowchart

![ResNet-50 System Design Flowchart](../assets/flowcharts/resnet50_system_design.png)

## Recorded Test Metrics (`support = 1,800`)

| Run | Test Accuracy (%) | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | **99.56%** | **0.9956** | **0.9956** | **1.0000** | **0.9998** |
| **Tuned (HPT)** | 99.39% | 0.9939 | 0.9939 | 0.9997 | 0.9986 |

---

## Dataset Class Distribution (Notebook Output)

| Bar Chart | Percentage Distribution |
| :---: | :---: |
| ![Class Distribution Bar Chart](../assets/outputs/resnet50/class_distribution_bar.png) | ![Class Distribution Pie Chart](../assets/outputs/resnet50/class_distribution_pie.png) |

---

## Baseline ResNet-50 Evaluation (Notebook Output)

| Confusion Matrix | Per-Class Accuracy |
| :---: | :---: |
| ![Baseline Confusion Matrix](../assets/outputs/resnet50/baseline_confusion_matrix.png) | ![Baseline Per-Class Accuracy](../assets/outputs/resnet50/baseline_per_class_accuracy.png) |

| ROC Curve | Precision–Recall Curve |
| :---: | :---: |
| ![Baseline ROC Curve](../assets/outputs/resnet50/baseline_roc_curve.png) | ![Baseline PR Curve](../assets/outputs/resnet50/baseline_pr_curve.png) |

---

## Tuned (HPT) ResNet-50 Evaluation (Notebook Output)

| Confusion Matrix (Tuned) | Per-Class Accuracy (Tuned) |
| :---: | :---: |
| ![Tuned Confusion Matrix](../assets/outputs/resnet50/tuned_confusion_matrix.png) | ![Tuned Per-Class Accuracy](../assets/outputs/resnet50/tuned_per_class_accuracy.png) |

---

## Baseline vs. Tuned Comparison (Notebook Output)

![Baseline vs Tuned Performance](../assets/outputs/resnet50/baseline_vs_tuned_comparison.png)
