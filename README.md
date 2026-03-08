# Bidirectional Cross-Attention CNN-ViT Hybrid
### Skin Lesion Classification on HAM10000

![Accuracy](https://img.shields.io/badge/Accuracy-89.4%25-brightgreen)
![F1](https://img.shields.io/badge/Weighted_F1-89.2%25-blue)
![AUC](https://img.shields.io/badge/Melanoma_AUC-0.981-orange)

## Overview
This project proposes **CrossAttnHybrid** — a novel architecture that fuses
EfficientNet-B3 (CNN) and Swin Transformer (ViT) via **bidirectional
cross-attention** for 7-class skin lesion classification.

## Architecture
- **CNN Stream:** EfficientNet-B3 → local texture features (1536-d)
- **ViT Stream:** Swin Transformer Tiny → global structure (768-d)
- **Fusion:** Bidirectional MultiheadAttention (8 heads, 512-d)
- **Classifier:** Linear(1024→256) → ReLU → BN → Dropout(0.5) → Linear(256→7)

## Results

| Model | Accuracy | Weighted F1 | Melanoma AUC |
|-------|----------|-------------|--------------|
| EfficientNet-B3 only | 84.0% | 83.0% | 0.950 |
| Swin Transformer only | 82.0% | 81.0% | 0.940 |
| Simple Concat Fusion | 87.0% | 86.0% | 0.960 |
| **CrossAttnHybrid (Ours)** | **89.4%** | **89.2%** | **0.981** |

## Dataset
[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
— 10,015 dermoscopic images, 7 classes

## How to Run
Open `fusion_architecture.ipynb` in Google Colab and run all cells.

## Visualizations
See the `plots/` folder for training curves, ablation study,
confusion matrix, and overfitting analysis.
