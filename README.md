# Deep Learning Assignment 1: Stress-Testing CNNs

## Overview
This project analyzes CNN behavior on CIFAR-10, focusing on failure modes and explainability rather than just achieving high accuracy.

## Configuration
- **Dataset:** CIFAR-10 (official train-test split)
- **Model:** ResNet-18 (trained from scratch)
- **Framework:** PyTorch
- **Random Seed:** 42

## Repository Structure
```
├── assignment.ipynb      # Main experiment notebook
├── report.pdf            # 6-page analysis report
├── checkpoints/          # Saved model weights
│   ├── baseline_best.pth
│   ├── baseline_final.pth
│   ├── augmented_best.pth
│   └── augmented_final.pth
├── results/              # Generated figures
│   ├── baseline_curves.png
│   ├── augmented_curves.png
│   ├── comparison_curves.png
│   ├── failure_case_*.png
│   └── gradcam_failure_*.png
└── data/                 # CIFAR-10 dataset (auto-downloaded)
```

## How to Reproduce Results

### Prerequisites
```bash
pip install torch torchvision numpy matplotlib scikit-learn opencv-python tqdm
```

### Running the Experiments
1. Open `assignment.ipynb` in Jupyter Notebook or Google Colab
2. Run all cells sequentially
3. Results will be saved to `results/` and `checkpoints/` directories

### Key Outputs
- **Baseline Model:** ~83% test accuracy
- **Augmented Model:** ~90% test accuracy (with RandomHorizontalFlip + RandomCrop)

## Experiment Summary

| Metric | Baseline | Augmented |
|--------|----------|-----------|
| Test Accuracy | ~83% | ~90% |
| Train-Val Gap | ~16% | ~5% |
| Overfitting | Significant | Reduced |

## Failure Cases Analyzed
1. **Bird → Frog** (100% confidence): Shape similarity
2. **Ship → Airplane** (100% confidence): Spurious background correlation
3. **Dog → Deer** (100% confidence): Inter-class visual similarity

## Explainability
Grad-CAM visualizations are provided for each failure case to understand model attention patterns.

## Authors
Deep Learning Course - IIT Jodhpur
