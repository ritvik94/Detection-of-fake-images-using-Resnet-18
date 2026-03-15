# DeepDetect 2025: Fake Image Detection using Custom ResNet-18

This repository contains a PyTorch implementation of a custom ResNet-18 architecture built from scratch to classify images as either "Real" or "Fake". The model achieves robust performance on the DeepDetect 2025 dataset and includes an export pipeline for ONNX deployment.

## Model Performance

The model was evaluated on a validation set of 21,776 images, achieving the following metrics:

* **Accuracy:** 95.09%
* **F1 Score:** 0.9509
* **ROC-AUC:** 0.9807

### Confusion Matrix
| | Predicted Real | Predicted Fake |
| :--- | :--- | :--- |
| **Actual Real** | 9,708 | 691 |
| **Actual Fake** | 378 | 10,999 |

## Architecture & Training

* **Model:** Custom ResNet-18 (implemented from scratch using PyTorch `nn.Module`).
* **Dataset:** [DeepDetect 2025](https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025) via Kaggle Hub.
* **Data Augmentation:** `Albumentations` pipeline including Random Resized Crop, Horizontal Flips, and Image Normalization (ImageNet standards).
* **Loss Function:** Cross-Entropy Loss with Label Smoothing (0.1) to prevent overconfidence.
* **Optimizer:** AdamW (`lr=0.001`, `weight_decay=1e-4`).
* **Learning Rate Scheduler:** StepLR (`step_size=10`, `gamma=0.5`).
* **Epochs:** 15 (Early stopping/Best model checkpointing utilized).

## Getting Started

### Prerequisites
Make sure you have the following libraries installed:
```bash
pip install torch torchvision albumentations scikit-learn matplotlib kagglehub tqdm onnx onnxscript
