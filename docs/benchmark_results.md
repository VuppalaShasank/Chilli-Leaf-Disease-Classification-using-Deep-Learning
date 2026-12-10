# Benchmark Results

Metrics below are extracted directly from the held-out test set evaluations (`1,800` images, 6 classes) in the five experiment notebooks under `notebooks/`.

## Held-Out Test Set Summary

| Model | Variant | Approx. Params | Test Accuracy (%) | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet-121** | Baseline | ~8.0M | **99.61** | **0.9961** | **0.9961** | **1.0000** | **0.9998** |
| **DenseNet-121** | HPT | ~8.0M | 99.17 | 0.9917 | 0.9917 | 0.9998 | 0.9990 |
| **EfficientNet-B4** | Baseline | ~19.0M | **99.61** | **0.9961** | **0.9961** | 0.9999 | 0.9997 |
| **EfficientNet-B4** | HPT | ~19.0M | 99.50 | 0.9950 | 0.9950 | 0.9999 | 0.9997 |
| **ResNet-50** | Baseline | ~25.6M | 99.56 | 0.9956 | 0.9956 | **1.0000** | **0.9998** |
| **ResNet-50** | HPT | ~25.6M | 99.39 | 0.9939 | 0.9939 | 0.9997 | 0.9986 |
| **MobileNetV2** | Baseline | ~3.4M | 99.44 | 0.9944 | 0.9944 | 0.9999 | 0.9993 |
| **MobileNetV2** | HPT | ~3.4M | 98.67 | 0.9866 | 0.9866 | 0.9998 | 0.9990 |
| **ConvNeXt-Tiny** | Baseline | ~28.6M | 99.33 | 0.9933 | 0.9933 | 0.9999 | 0.9994 |
| **ConvNeXt-Tiny** | HPT | ~28.6M | 99.44 | 0.9944 | 0.9944 | 0.9999 | 0.9996 |

## Key Takeaways
- **Top Accuracy**: Baseline **DenseNet-121** and **EfficientNet-B4** tied at **99.61%** test accuracy (`0.9961` Macro F1).
- **Best Accuracy-to-Size Ratio**: **MobileNetV2** (~3.4M params) reached **99.44%** accuracy, making it ideal for mobile or edge deployment.
- **Effect of HPT**: ConvNeXt-Tiny improved slightly with HPT (`99.33%` → `99.44%`), whereas the other four architectures already achieved near-saturated performance with the simple baseline head.

Generate a visual comparison chart locally with:

```bash
python scripts/compare_models.py
```
