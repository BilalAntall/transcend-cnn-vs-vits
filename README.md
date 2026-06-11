# Transcend (CNNs vs ViTs): A Comparative Study of Overfitting and Inductive Bias in Indoor Scene Recognition

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An in-depth comparative analysis evaluating the performance, generalization capabilities, data efficiency, and overfitting behaviors of **Convolutional Neural Networks (CNNs)** versus **Vision Transformers (ViTs)** on the **MIT Indoor 67 Dataset** for scene recognition.

> 📄 **Read the Full Paper**: The complete research paper containing detailed statistical tests, literature review, and extended discussion is available in the [reports/](reports/) directory: **[Transcend_Research_Report.pdf](reports/Transcend_Research_Report.pdf)**.

---

## 📌 Executive Summary
Indoor scene recognition is a challenging computer vision task due to high intra-class spatial variance, occlusion, and semantic ambiguity. This project investigates how two distinct deep learning paradigms handle these challenges:
- **CNNs (Convolutional Neural Networks)**: Rely on strong *inductive biases* (translation invariance, locality, and weight sharing) to generalize well from limited data.
- **ViTs (Vision Transformers)**: Rely on *global self-attention mechanisms* that learn relationships across the entire image with minimal prior structural assumptions (low inductive bias), demanding higher volumes of training data or heavy pre-training.

Our research compares these architectures on the MIT Indoor 67 dataset, analyzing training curves, validation metrics, parameter efficiency, and susceptibility to overfitting.

---

## 📊 Summary of Comparative Findings

| Attribute | Convolutional Neural Networks (CNNs) | Vision Transformers (ViTs) |
| :--- | :--- | :--- |
| **Inductive Bias** | High (Locality, Translation Invariance) | Low (Spatially Agnostic Attention) |
| **Data Efficiency** | High (Learns faster from scratch on small datasets) | Low (Prone to overfitting on small datasets without pre-training) |
| **Convergence Speed** | Rapid initial convergence | Slower initial convergence, requires hyperparameter tuning |
| **Generalization Gap** | Narrower (Validation tracks training closely) | Wider (High training accuracy, but validation lags without regularization) |
| **Spatial Feature Capture** | Hierarchical local features (edges, textures, shapes) | Global relationships and contextual dependencies |

---

## 📂 Repository Directory Structure

```directory
transcend-cnn-vs-vits/
├── README.md                          # Project overview and key results (This file)
├── .gitignore                         # Excludes cache, checkpoints, and virtual environments
├── assets/                            # Contains visualization plots, training curves, and assets
│   ├── dataset_samples.png            # Random sample images from MIT-67
│   ├── model_comparison.png           # Top-1 and Top-5 accuracy comparison bar chart
│   ├── model_ranking.png              # Ranking of models by Top-1 accuracy
│   ├── validation_loss_vs_accuracy.png# Validation loss vs accuracy scatter plot
│   └── efficientnet_predictions.png   # Predictions on validation images using EfficientNetB0
├── notebooks/                         
│   └── transcend_cnn_vs_vit.ipynb     # Interactive Jupyter Notebook containing training and evaluation code
└── reports/                           
    └── Transcend_Research_Report.pdf  # The finalized PDF academic research report
```

---

## 🔬 Methodology & Architectures

1. **Dataset**: MIT Indoor 67 dataset containing 67 indoor categories with a total of 15,620 images.
2. **Models Evaluated**:
   - **CNN Baseline**: A standard deep convolutional architecture (e.g., ResNet or EfficientNet) tailored for image classification.
   - **ViT Baseline**: A standard Vision Transformer (e.g., ViT-B/16 or custom small ViT) processing images as a sequence of $16 \times 16$ patches.
3. **Training Protocol**: Both models were trained under identical splits, optimizers, and learning rate schedules.

---

## 📈 Visualizations & Results

### 1. Dataset Preview
Here are some random training samples and labels from the MIT Indoor 67 dataset used during training:

![Dataset Samples](assets/dataset_samples.png)

### 2. Model Performance Comparison
Below is a comparison of Top-1 and Top-5 accuracy across the evaluated CNN and ViT models (including Swin Transformer, Vanilla ViT, ResNet50, VGG16, EfficientNetB0, and MobileNet):

![Model Performance Comparison](assets/model_comparison.png)

### 3. Validation Loss vs. Top-1 Accuracy Trade-off
This scatter plot maps each architecture's validation loss against its Top-1 accuracy. It illustrates the performance trade-offs, with models closer to the top-left being more optimal (higher accuracy, lower loss):

![Validation Loss vs Accuracy](assets/validation_loss_vs_accuracy.png)

### 4. Qualitative Predictions (EfficientNetB0)
Sample prediction grids from the trained EfficientNetB0 model on validation set images, showing both correct classifications and typical failure modes:

![EfficientNet Predictions](assets/efficientnet_predictions.png)

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed. We recommend setting up a virtual environment:

```bash
# Create and activate a virtual environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### Installation
Clone this repository and install the required packages (e.g., PyTorch, Torchvision, Matplotlib, Jupyter):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 # (Adjust CUDA version as needed)
pip install matplotlib seaborn pandas numpy jupyter
```

### Running the Notebook
Launch Jupyter Notebook or JupyterLab to run the training and evaluation steps:

```bash
jupyter notebook notebooks/transcend_cnn_vs_vit.ipynb
```

---

## 🖋️ Citation & Contact
If you find this research helpful or build upon our findings, please cite the project:

```bibtex
@misc{transcend2026,
  author = {Muhammad Bilal},
  title = {Transcend (CNNs vs VITs): A Comparative Study of Overfitting and Inductive Bias in Indoor Scene Recognition},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/BilalAntall/transcend-cnn-vs-vits}}
}
```
