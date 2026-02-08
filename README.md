# 🌱 Crop Disease Detection: Comparative Analysis 

**A comprehensive benchmark study comparing ResNet50, EfficientNetV2-S, and ConvNeXt-Tiny for automated crop disease detection using the PlantVillage dataset.**

## 🏆 Key Results

| Model | Test Accuracy | Parameters | Model Size | Improvement over Baseline |
|-------|---------------|------------|------------|---------------------------|
| **ResNet50** (Baseline) | 94.67% | 25.6M | 98MB | — |
| **EfficientNetV2-S** | 99.02% | 21.5M | 88MB | +4.35% |
| **ConvNeXt-Tiny** | **99.80%** ⭐ | 27.8M | 106MB | **+5.13%** |

> **ConvNeXt-Tiny achieves near-perfect 99.80% accuracy on test set, demonstrating state-of-the-art performance for crop disease classification.**


## 🎯 Overview

This project provides a comprehensive comparison of three modern convolutional neural network architectures for automated crop disease detection:
1. **ResNet50** (2015) - Classic residual network as baseline
2. **EfficientNetV2-S** (2021) - Neural architecture search optimized
3. **ConvNeXt-Tiny** (2022) - Modern CNN with Vision Transformer design principles

The study demonstrates how architectural innovations from computer vision research translate to practical agricultural applications, achieving **99.80% accuracy** on the PlantVillage dataset.

## ✨ Key Features

- **🔬 Comprehensive Comparison**: Side-by-side evaluation of three important CNN architectures
- **📊 Detailed Analysis**: Per-class, per-crop, and confusion matrix analysis
- **⚡ Efficient Training**: Mixed precision training, cosine annealing, early stopping
- **📈 Visualization**: Complete training curves and performance comparison plots
- **🎯 Practical Focus**: Real-world agricultural application with 27 disease classes
- **📝 Research Ready**: All materials for academic paper submission

## 📚 Dataset

**PlantVillage Dataset** - 50,257 images across 27 classes
- **Crops**: Apple, Corn, Grape, Pepper, Potato, Tomato
- **Classes**: 27 different disease and healthy conditions
- **Split**: 70% train (35,168), 15% validation (7,528), 15% test (7,561)
- **Image Size**: 256×256 pixels (resized to 224×224 for training)

**Dataset Statistics**:
Apple: 4 classes × ~1,400 images each
Corn: 4 classes × ~1,100 images each
Grape: 4 classes × ~1,100 images each
Pepper: 2 classes × ~600 images each
Potato: 3 classes × ~850 images each
Tomato: 10 classes × ~2,700 images each


## 🏗️ Architectures

### 1. **ResNet50** (Baseline)
- **Year**: 2015
- **Key Innovation**: Residual connections for training very deep networks
- **Parameters**: 25.6 million
- **Test Accuracy**: 94.67%

### 2. **EfficientNetV2-S**
- **Year**: 2021  
- **Key Innovation**: Compound scaling + neural architecture search
- **Parameters**: 21.5 million
- **Validation Accuracy**: 99.02% (test pending)

### 3. **ConvNeXt-Tiny** ⭐ **Best Performing**
- **Year**: 2022
- **Key Innovation**: Modernized ResNet with Vision Transformer principles
- **Parameters**: 27.8 million
- **Test Accuracy**: 99.80%

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Setup Environment

```bash
# Clone repository
git clone https://github.com/Sujal-0731/Crop_Diesease_Detection_minor_project-Classification-.git
cd crop-disease-detection

# Create conda environment (recommended)
conda create -n crop_disease python=3.9
conda activate crop_disease

# Install PyTorch (visit pytorch.org for your specific CUDA version)
conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia

# Install remaining dependencies
pip install -r requirements.txt

⚡ Quick Start
1. Prepare Dataset
Download the PlantVillage dataset from Kaggle and organize it as:

text
train_split/          # 35,168 images (70%)
val/                  # 7,528 images (15%)  
test/                 # 7,561 images (15%)
2. Train a Model
bash
# Train ConvNeXt-Tiny (recommended, ~2 hours on RTX 4050)
python scripts/training/train_convnext.py

# Train EfficientNetV2-S (~1.5 hours)
python scripts/training/train_efficientnet.py

# Train ResNet50 (~1 hour)
python scripts/training/train_resnet50.py
