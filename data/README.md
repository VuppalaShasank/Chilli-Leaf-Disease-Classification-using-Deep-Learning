# Dataset Directory

Place the **Chili Leaf Disease Augmented Dataset** inside `data/raw/` so that each of the 6 disease classes is a direct subdirectory:

```text
data/
├── raw/
│   ├── Bacterial Spot/
│   ├── Cercospora Leaf Spot/
│   ├── Curl Virus/
│   ├── Healthy Leaf/
│   ├── Nutrition Deficiency/
│   └── White spot/
└── splits/          # Created automatically by scripts/split_dataset.py
    ├── train/
    ├── val/
    └── test/
```

## Dataset Details
- **Source**: Kaggle (`chilli-datase-mendleev/Chili Leaf Disease Augmented Dataset`)
- **Classes**: 6 balanced classes (~2,000 images per class, ~12,000 images total)
- **Split Protocol**: Stratified 70% Train / 15% Validation / 15% Test (`seed=42`)

> **Note**: Folder names (`Nutrition Deficiency`, `White spot`) match the original Kaggle dataset directory names used by PyTorch `ImageFolder` across all notebooks.

## Generating the Split

```bash
python scripts/split_dataset.py --raw-dir data/raw --split-dir data/splits --seed 42
```
