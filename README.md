# CIFAR-10 CNN Image Classification — Built from Scratch

A convolutional neural network (CNN) built from scratch in PyTorch to perform 10-class classification on the CIFAR-10 dataset, achieving a final test accuracy of approximately **88–91%**. This project is **learning-oriented**, with detailed English comments and theoretical explanations included at every stage of the Notebook.

---

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 32×32 RGB color images across 10 classes:

| ID | Class |
|:---:|:---:|
| 0 | airplane |
| 1 | automobile |
| 2 | bird |
| 3 | cat |
| 4 | deer |
| 5 | dog |
| 6 | frog |
| 7 | horse |
| 8 | ship |
| 9 | truck |

50,000 training images and 10,000 test images. The dataset is automatically downloaded on first run.

---

## Network Architecture

A VGG-style 4-block convolutional network with approximately **7M** parameters:

```
Input [B, 3, 32, 32]
  ↓
Block 1: Conv(3→64)×2    + BN + ReLU → MaxPool  →  [B, 64,  16, 16]
Block 2: Conv(64→128)×2  + BN + ReLU → MaxPool  →  [B, 128,  8,  8]
Block 3: Conv(128→256)×2 + BN + ReLU → MaxPool  →  [B, 256,  4,  4]
Block 4: Conv(256→512)×2 + BN + ReLU → GlobalAvgPool → [B, 512, 1, 1]
  ↓
Linear(512→256) → BN → ReLU → Dropout(0.5) → Linear(256→10)
  ↓
Output [B, 10]
```

---

## Training Configuration

| Hyperparameter | Value |
|:---|:---|
| Batch Size | 128 |
| Epochs | 30 |
| Optimizer | SGD + Nesterov Momentum (0.9) |
| Initial Learning Rate | 0.1 |
| LR Scheduler | Cosine Annealing (CosineAnnealingLR) |
| Weight Decay | 5e-4 |
| Data Augmentation | RandomCrop + RandomHorizontalFlip + ColorJitter |
| Regularization | Dropout + Weight Decay + Label Smoothing (0.1) |
| Weight Initialization | Kaiming Normal (conv layers) / Xavier (fully-connected layers) |

---

## Project Structure

```
CNNCIFAR-10/
├── CIFAR10_CNN.ipynb          # Main Notebook (contains all code and explanations)
├── best_model.pth             # Best model weights
├── cifar10_cnn_checkpoint.pth # Full training checkpoint
├── sample_images.png          # Dataset sample display
├── lr_schedule.png            # Learning rate schedule curve
├── training_curves.png        # Train/test loss and accuracy curves
├── confusion_matrix.png       # Confusion matrix
├── per_class_accuracy.png     # Per-class accuracy
├── predictions.png            # Prediction visualization
└── data/                      # CIFAR-10 dataset (auto-downloaded)
```

---

## Quick Start

### 1. Clone the Project

```bash
git clone https://github.com/<your-username>/CNNCIFAR-10.git
cd CNNCIFAR-10
```

### 2. Install Dependencies

```bash
pip install torch torchvision scikit-learn seaborn matplotlib
```

> **GPU Acceleration**: Installing the PyTorch build matching your CUDA version can dramatically speed up training. Apple M-series chips will automatically use MPS acceleration.

### 3. Run the Notebook

```bash
jupyter notebook CIFAR10_CNN.ipynb
```

Execute each cell in order to complete the full training and evaluation pipeline.

---

## Notebook Content Guide

| Stage | Content |
|:---:|:---|
| Stage 1 | Environment setup, library imports, device detection |
| Stage 2 | Data loading, normalization, data augmentation |
| Stage 3 | Dataset visualization |
| Stage 4 | CNN model definition and weight initialization |
| Stage 5 | Loss function, optimizer, learning rate scheduler |
| Stage 6 | Training and validation loops |
| Stage 7 | Training curve visualization |
| Stage 8 | Confusion matrix and classification report |
| Stage 9 | Prediction result visualization |
| Stage 10 | Model saving and single-image inference |

---

## Visualization Results

<table>
  <tr>
    <td align="center"><img src="sample_images.png" width="420"/><br/>Dataset Samples</td>
    <td align="center"><img src="training_curves.png" width="420"/><br/>Training Curves</td>
  </tr>
  <tr>
    <td align="center"><img src="confusion_matrix.png" width="420"/><br/>Confusion Matrix</td>
    <td align="center"><img src="per_class_accuracy.png" width="420"/><br/>Per-Class Accuracy</td>
  </tr>
</table>

---

## Directions for Further Improvement

- Use modern architectures such as **ResNet / DenseNet** to improve accuracy
- Introduce stronger data augmentation strategies such as **Mixup / CutMix**
- Apply transfer learning with **ImageNet pretrained weights**
- Add a **Warmup** learning rate strategy

---

## References

- [CIFAR-10 Official Site](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch Official Documentation](https://pytorch.org/docs/)
- Karen Simonyan & Andrew Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGGNet, 2014)
