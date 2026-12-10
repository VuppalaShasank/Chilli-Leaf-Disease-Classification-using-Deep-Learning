# Methodology

## 1. Dataset & Splitting
- **Dataset**: Chili Leaf Disease Augmented Dataset (6 balanced classes, ~2,000 images/class, ~12,000 total images).
- **Classes**: `Bacterial Spot`, `Cercospora Leaf Spot`, `Curl Virus`, `Healthy Leaf`, `Nutrition Deficiency`, `White spot`.
- **Partitioning**: Stratified **70% Train / 15% Validation / 15% Test** (`seed=42`, `support = 1,800` test samples).

## 2. Preprocessing & Augmentation
- **Resize**: `224 × 224` pixels.
- **Normalization**: ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Train-only Augmentation**: Random horizontal flip, random rotation (`±8°`), and color jitter (`brightness=0.15, contrast=0.15, saturation=0.15`).

## 3. Two-Stage Transfer Learning Protocol
All five ImageNet-pretrained architectures (`resnet50`, `densenet121`, `efficientnet_b4`, `mobilenet_v2`, `convnext_tiny`) share the same training schedule:

1. **Stage 1 — Classifier Head Adaptation (5 epochs)**:
   - Backbone parameters frozen.
   - Only the custom 6-class classifier head is trained with Adam (`lr = 1e-3`).
   - Best checkpoint selected by validation accuracy.
2. **Stage 2 — End-to-End Fine-Tuning (10 epochs)**:
   - Best Stage-1 checkpoint loaded; entire network unfrozen.
   - All layers fine-tuned with Adam (`lr = 1e-4`), Cross-Entropy loss, batch size `32`, and Automatic Mixed Precision (AMP on CUDA).

## 4. Hyperparameter Tuning (HPT)
- Replaces the single linear/dropout head with a two-layer MLP head (`Linear(in_features, hidden_units) -> ReLU -> Dropout -> Linear(hidden_units, 6)`).
- Searches Stage-1 combinations of learning rate, dropout (`0.3`, `0.5`), and hidden units (`256`, `512`), then fine-tunes the top Stage-1 configuration in Stage-2.
