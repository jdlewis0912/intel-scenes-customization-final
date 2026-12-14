# Intel Scenes Classification — Deep Learning Final Project

**Author:** Jasmine Lewis  
**Project:** Practical Customization in Deep Learning (PyTorch)

## Project Overview

This project develops a deep learning scene classification system using the Intel Image Classification dataset. The objective is to evaluate custom activation functions, neural network layers, loss functions, and evaluation metrics while comparing classification performance and computational efficiency.

The project includes baseline CNNs, data augmentation, transfer learning, custom neural network components, controlled ablation experiments, error analysis, and model export for deployment on resource-constrained devices.

## Dataset

**Data Source:** [Intel Image Classification — Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification/data)

The dataset contains six scene categories:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

| Dataset Split | Images |
|---|---:|
| Training | 12,630 |
| Validation | 1,404 |
| Testing | 2,996 |
| Total | 17,030 |

A stratified 90/10 training and validation split was created using a fixed random seed of 42. The provided test dataset was reserved for independent evaluation. The unlabeled prediction dataset was excluded.

## Environment Setup

The project was developed using Python, Jupyter Notebook, Visual Studio Code, and PyTorch in a CPU-based environment.

### Dependencies

- torch
- torchvision
- numpy
- pandas
- scikit-learn
- matplotlib
- tqdm
- tensorboard

All required dependencies are listed in `requirements.txt`.

### Clone Repository

```bash
git clone https://github.com/jdlewis0912/intel-scenes-customization-final.git
```

```bash
cd intel-scenes-customization-final
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt jupyter nbconvert
```

### Dataset Preparation

Download and extract the Intel Image Classification dataset from Kaggle into the following directory structure:

```text
data/
    seg_train/
        seg_train/
            buildings/
            forest/
            glacier/
            mountain/
            sea/
            street/
    seg_test/
        seg_test/
            buildings/
            forest/
            glacier/
            mountain/
            sea/
            street/
```

The dataset is excluded from version control due to its size and must be downloaded separately.

## Run Commands

Launch the Jupyter notebook:

```bash
jupyter notebook week8_final_project.ipynb
```

Alternatively, open the notebook in Visual Studio Code, select the appropriate Python kernel, and select **Run All**.

To execute the complete notebook from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 week8_final_project.ipynb
```

To view TensorBoard training logs after execution:

```bash
tensorboard --logdir logs
```

An internet connection is required for the initial download of pretrained MobileNetV3-Small weights.

## Notebook Organization

| Section | Description |
|---|---|
| 0 | Repo, Environment, and VS Code/GitHub Setup |
| 1 | Data Preparation & Reproducibility |
| 2 | Custom Components (Implement & Test) |
| 3 | Models (Baseline, Augmented, Transfer, Custom) |
| 4 | Model Evaluation & Recommendation |
| 5 | Required Ablations |
| 6 | Visualizations & Error Analysis |
| 7 | Final Report |

## Custom Components

The following reusable PyTorch components were implemented and tested.

| Component | Type | Verification |
|---|---|---|
| Swish | Activation | Passed |
| HardSwish | Activation with custom backward | Passed |
| ResidualConv | Residual layer | Passed |
| SqueezeExcite2d | Channel attention | Passed |
| LabelSmoothingCrossEntropy | Loss function | Passed |
| FocalLossMulticlass | Loss function | Passed |
| MacroF1Meter | Evaluation metric | Passed |
| TopKAccuracy | Evaluation metric | Passed |

Verification included gradient checking, shape validation, finite-gradient testing, and comparisons against reference implementations.

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Random Seed | 42 |
| Image Size | 224 × 224 |
| Batch Size | 64 |
| Epochs | 3 |
| Optimizer | AdamW |
| CNN Learning Rate | 0.001 |
| Transfer Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| DataLoader Workers | 0 |
| Device | CPU |
| Checkpoint Selection | Validation Macro-F1 |

## Model Evaluation Results

Five model configurations were implemented, trained, and evaluated.

| Model | Test Accuracy | Test Macro-F1 | Size (MB) | CPU Latency (ms) |
|---|---:|---:|---:|---:|
| Baseline CNN | 78.14% | 0.7794 | 0.3774 | 3.69 |
| Augmented CNN | 75.60% | 0.7474 | 0.3774 | 2.90 |
| Transfer Frozen | 90.65% | 0.9086 | 5.8601 | 10.14 |
| Transfer Fine-Tuned | **92.79%** | **0.9294** | 5.8601 | 7.60 |
| CustomNet | 78.77% | 0.7900 | 0.5213 | 2.95 |

The fully fine-tuned MobileNetV3-Small achieved the highest predictive performance, improving test accuracy by 14.65 percentage points over the baseline CNN.

CustomNet also improved upon the baseline CNN while maintaining a compact architecture and low inference latency.

## Ablation Experiments

Three controlled ablation experiments were conducted using consistent dataset splits, augmentation policies, random seeds, optimizers, learning rates, batch sizes, and training epochs.

### Activation Ablation

| Activation | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| ReLU | 79.49% | 0.7944 |
| Swish | **79.91%** | **0.8002** |
| HardSwish | 79.49% | 0.7951 |

Swish achieved the highest validation Macro-F1 among the evaluated activation functions.

### Loss Ablation

| Loss Function | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| Cross-Entropy | 79.91% | 0.8002 |
| Label Smoothing (ε = 0.1) | **79.99%** | **0.8003** |
| Focal Loss (γ = 2) | 78.49% | 0.7837 |

Label smoothing achieved a marginal improvement over standard cross-entropy. Focal loss performed worse under the selected training conditions.

### Layer Ablation

| Configuration | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| With ResidualConv + SE | **79.91%** | **0.8002** |
| Without ResidualConv + SE | 77.64% | 0.7746 |

The combination of ResidualConv and SqueezeExcite2d produced the largest improvement among the custom component experiments, increasing validation Macro-F1 by approximately 2.56 percentage points.

## Visualizations and Error Analysis

The project generates training and validation curves, confusion matrices, classification reports, ablation comparisons, model efficiency comparisons, and representative misclassified images.

The recommended model correctly classified 2,780 of 2,996 test images, resulting in an overall error rate of 7.21%.

The most frequent classification errors involved visually similar scene categories, particularly mountain versus glacier and buildings versus street.

Potential contributing factors include similar textures, snow-covered mountain peaks, architectural structures, roadways, lighting conditions, and horizon features.

## Recommended Model

The fully fine-tuned MobileNetV3-Small is recommended based on its validation and test performance.

| Metric | Result |
|---|---:|
| Test Top-1 Accuracy | 92.79% |
| Test Macro-F1 | 0.9294 |
| Accuracy Improvement Over Baseline | 14.65 percentage points |
| Mean CPU Inference Latency | 7.60 ms |
| Exported TorchScript Model Size | 6.27 MB |

MobileNetV3-Small is recommended for desktop applications and mobile devices capable of supporting its computational requirements.

CustomNet provides an alternative for highly resource-constrained devices because of its smaller model size and lower inference latency.

## Model Export

The recommended model was successfully exported using TorchScript. Exported model predictions were verified against the original PyTorch model.

The deployment metadata includes class labels, image preprocessing requirements, normalization parameters, and model performance metrics.

## Artifact Locations

| Artifact | Location |
|---|---|
| Project Notebook | `week8_final_project.ipynb` |
| Dependencies | `requirements.txt` |
| Final Report | `report.md` |
| Sample Images | `plots/sample_images.png` |
| Class Distribution | `plots/class_distribution.csv` |
| Component Tests | `plots/component_tests.csv` |
| Model Summary | `plots/model_summary.csv` |
| Training Results | `plots/training_results.csv` |
| Model Evaluation | `plots/model_evaluation.csv` |
| Baseline Comparison | `plots/baseline_comparison.csv` |
| Model Recommendation | `plots/model_recommendation.csv` |
| Activation Ablation | `plots/activation_ablation.csv` |
| Loss Ablation | `plots/loss_ablation.csv` |
| Layer Ablation | `plots/layer_ablation.csv` |
| Combined Ablation Results | `plots/all_ablation_results.csv` |
| Ablation Comparison | `plots/ablation_comparison.csv` |
| Training Loss Curves | `plots/training_curves_loss.png` |
| Top-1 Accuracy Curves | `plots/training_curves_top1.png` |
| Top-5 Accuracy Curves | `plots/training_curves_top5.png` |
| Macro-F1 Curves | `plots/training_curves_macro_f1.png` |
| Confusion Matrix | `plots/confusion_matrix.png` |
| Normalized Confusion Matrix | `plots/confusion_matrix_normalized.png` |
| Classification Report | `plots/classification_report.csv` |
| Representative Errors | `plots/representative_errors.png` |
| Error Analysis Summary | `plots/error_analysis_summary.csv` |
| Model Efficiency | `plots/model_efficiency.png` |
| Prediction Confidence | `plots/confidence_distribution.png` |
| Exported TorchScript Model | `artifacts/best_model.pt` |
| Deployment Metadata | `artifacts/model_metadata.json