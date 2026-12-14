## 7. Final Report

### Project Overview

The objective of this project was to develop and evaluate a deep learning scene classification system using the Intel Image Classification dataset. Custom activation functions, neural network layers, loss functions, and evaluation metrics were implemented in PyTorch to investigate their effects on classification performance and computational efficiency.

The dataset contained six scene categories and was divided into 12,630 training images, 1,404 validation images, and 2,996 test images using a stratified split and a fixed random seed of 42.

### Design Choices and Hyperparameters

Five model configurations were evaluated: Baseline CNN, Augmented CNN, frozen MobileNetV3-Small, fully fine-tuned MobileNetV3-Small, and CustomNet.

CustomNet incorporated Swish activation, ResidualConv, and SqueezeExcite2d to improve feature extraction and channel attention. HardSwish was implemented using a custom autograd function. Label smoothing and focal loss were evaluated as alternatives to standard cross-entropy.

All eight custom components successfully passed their respective gradient, functional, or reference comparison tests.

Training was conducted on a CPU using three epochs, a batch size of 64, the AdamW optimizer, and weight decay of 0.0001. The learning rate was 0.001 for the CNN models and 0.0001 for transfer learning. Images were processed at 224 × 224 pixels using ImageNet normalization.

### Model Evaluation

| Model | Test Accuracy | Macro-F1 | Model Size (MB) | CPU Latency (ms) |
|---|---:|---:|---:|---:|
| Baseline CNN | 78.14% | 0.7794 | 0.3774 | 3.69 |
| Augmented CNN | 75.60% | 0.7474 | 0.3774 | 2.90 |
| Transfer Frozen | 90.65% | 0.9086 | 5.8601 | 10.14 |
| Transfer Fine-Tuned | 92.79% | 0.9294 | 5.8601 | 7.60 |
| CustomNet | 78.77% | 0.7900 | 0.5213 | 2.95 |

The fully fine-tuned MobileNetV3-Small achieved the highest validation Macro-F1 of 0.9380 and test accuracy of 92.79%, improving test accuracy by 14.65 percentage points over the baseline CNN.

CustomNet achieved a smaller improvement over the baseline while maintaining a compact architecture. Data augmentation alone did not improve performance within the three-epoch training budget, suggesting that additional training or a less aggressive augmentation policy may be beneficial.

### Ablation Analysis

| Experiment | Configuration | Validation Accuracy | Macro-F1 |
|---|---|---:|---:|
| Activation | ReLU | 79.49% | 0.7944 |
| Activation | Swish | 79.91% | 0.8002 |
| Activation | HardSwish | 79.49% | 0.7951 |
| Loss | Cross-Entropy | 79.91% | 0.8002 |
| Loss | Label Smoothing | 79.99% | 0.8003 |
| Loss | Focal Loss | 78.49% | 0.7837 |
| Layer | With ResidualConv + SE | 79.91% | 0.8002 |
| Layer | Without ResidualConv + SE | 77.64% | 0.7746 |

Swish produced the highest Macro-F1 among the activation functions. Its smooth, nonlinear behavior may support improved gradient flow compared with ReLU.

Label smoothing produced the highest Macro-F1 among the loss functions, although its improvement over standard cross-entropy was negligible. Focal loss performed worse under the selected training conditions.

The combination of ResidualConv and SqueezeExcite2d produced the largest improvement among the custom component experiments, increasing Macro-F1 by approximately 2.56 percentage points while increasing parameter count by only 0.43%.

### Error Analysis

The recommended model correctly classified 2,780 of the 2,996 test images, resulting in an overall error rate of 7.21%.

Forest was the best-performing class, with 99.16% accuracy, while glacier was the most challenging class, with 81.74% accuracy.

The most frequent classification errors included:

- Glacier classified as mountain: 74 images.
- Buildings classified as street: 32 images.
- Mountain classified as glacier: 29 images.
- Street classified as buildings: 20 images.

Visual inspection revealed substantial similarities between mountain and glacier images, including snow-covered peaks, rocky textures, and mountainous backgrounds. Buildings and street images frequently contained both architectural structures and roadways, making their boundaries difficult to distinguish.

Several glacier and mountain images classified as sea contained prominent bodies of water and visible horizon lines. Differences in lighting, shadows, and image contrast may also contribute to classification difficulty.

Some incorrect predictions had confidence scores exceeding 98%, demonstrating that high prediction confidence does not necessarily indicate correct classification.

### Practical Recommendations and Conclusion

The fully fine-tuned MobileNetV3-Small is recommended for desktop applications and mobile devices capable of supporting its computational requirements. It provides the strongest predictive performance, with 92.79% test accuracy and a mean CPU inference latency of approximately 7.60 milliseconds.

For highly resource-constrained devices, CustomNet provides an alternative with a model size of approximately 0.52 MB and mean CPU inference latency of 2.95 milliseconds, although its classification accuracy is lower.

The recommended MobileNetV3-Small model was successfully exported using TorchScript, producing a 6.27 MB deployment artifact. Exported model predictions were verified against the original model.

Overall, the results demonstrate that transfer learning provides the greatest accuracy improvement, while custom residual learning and channel attention offer measurable benefits for compact neural network architectures.

Limitations include the three-epoch training budget, CPU-based benchmarking, a single random seed, and the combined evaluation of residual learning and channel attention. Future work should investigate longer training schedules, multiple random seeds, confidence calibration, model quantization, and benchmarking on actual mobile hardware.