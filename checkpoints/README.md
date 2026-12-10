# Checkpoints Directory

Trained PyTorch model weights (`*.pth`) are stored here during training and ignored by git (see `.gitignore`).

## Expected Checkpoint Naming Convention

When training via `scripts/train.py`, checkpoints are saved under `checkpoints/<model_name>/`:

- `<model_name>_stage1_best.pth`: Best Stage-1 checkpoint (frozen backbone, classifier head only)
- `<model_name>_baseline_best.pth`: Best Stage-2 baseline checkpoint (full-network fine-tuning)
- `<model_name>_hpt_stage1_best.pth`: Best Stage-1 checkpoint from hyperparameter tuning
- `<model_name>_hpt_best.pth`: Best Stage-2 checkpoint from hyperparameter tuning

Supported `<model_name>` values:
- `convnext_tiny`
- `densenet121`
- `efficientnet_b4`
- `mobilenet_v2`
- `resnet50`
