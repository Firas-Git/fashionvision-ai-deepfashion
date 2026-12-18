# Fashion-MNIST Report — Original Project Stage

> **Execution status:** Completed. Metrics below were generated from saved checkpoints evaluated on the official test set. Best accuracy: **CNN (0.9180)**.

## 1. Abstract
This project develops and compares two neural classifiers for the ten Fashion-MNIST garment categories: a fully connected multilayer perceptron (MLP) and a custom convolutional neural network (CNN). Images are normalized and the official training partition is split into training and validation subsets. Validation loss selects checkpoints; the official test partition is reserved for final evaluation. The implemented pipeline reports accuracy, macro precision, recall and F1, per-class metrics, confusion matrices, and inference time. **Test results:** MLP: accuracy 0.8800, macro-F1 0.8784, CNN: accuracy 0.9180, macro-F1 0.9179.

## 2. Introduction
Automated image categorization can organize visual product collections and reduce repetitive labeling. Fashion images vary by shape and appearance, making them suitable for comparing dense networks with convolutional architectures that encode local spatial structure.

## 3. Problem Statement
Given a 28Ã—28 grayscale image, predict one of ten Fashion-MNIST clothing categories. This is single-label, ten-class supervised classification.

## 4. Objectives
Explore the dataset; implement preprocessing; train two from-scratch models; evaluate them under a leakage-safe protocol; generate interpretable artifacts; and provide a local inference demonstration.

## 5. Theoretical Background
A neural network maps input tensors to class logits. ReLU provides nonlinear transformations, dropout regularizes dense layers, and softmax converts logits to class probabilities. Cross-entropy is minimized with Adam. Convolutional filters reuse local weights across image locations, while pooling reduces spatial resolution. These inductive biases can help on image data.

## 6. Dataset Description
Fashion-MNIST contains 70,000 grayscale 28Ã—28 examples across T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. The official training set has 60,000 samples and the official test set has 10,000. `torchvision.datasets.FashionMNIST` downloads source files locally when needed.

## 7. Data Preprocessing
`ToTensor` maps grayscale values to [0,1]; normalization `(xâˆ’0.5)/0.5` maps them to [âˆ’1,1]. A fixed seed splits the official training partition into 54,000 training and 6,000 validation examples. The official test partition is never used for training or validation.

## 8. Methodology
Both models use the same split, batch size 128, Adam learning rate 0.001, cross-entropy loss, maximum ten epochs, and validation-loss checkpointing with patience three. Seed 42 supports repeatability. CUDA is selected when available; otherwise training uses CPU.

## 9. MLP Architecture
The MLP flattens 784 input values, applies dense widths 512 and 256 with ReLU and dropout, then maps to ten logits.

## 10. CNN Architecture
The CNN uses 3Ã—3 convolutional layers with 32 and 64 channels, batch normalization, ReLU, and 2Ã—2 max pooling. A 128-unit dense layer with dropout feeds the ten-class output.

## 11. Experimental Setup
Implementation is in `src/`; notebooks provide staged explanation and execution. Data is downloaded with torchvision. The test set is evaluated only after checkpoint selection. Environment, device, timing, configuration, and metrics are written as run artifacts.

## 12. Training Procedure
Each epoch records training and validation loss and accuracy. The checkpoint with lowest validation loss is saved. Early stopping halts after three consecutive epochs without improvement. Curves are generated in `results/figures/`.

## 13. Evaluation Metrics
Accuracy is the share of correct predictions. Precision is the fraction of predicted class members that are correct; recall is the fraction of actual class members recovered. Macro averages weight classes equally. Confusion matrices show true/predicted class counts. The reported milliseconds per image represent amortized forward-pass time during batched inference; this is not single-image end-to-end latency and excludes preprocessing.

## 14. Experimental Results

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Amortized batched forward ms/image |
|---|---:|---:|---:|---:|---:|
| MLP | 0.8800 | 0.8808 | 0.8800 | 0.8784 | 0.0088 |
| CNN | 0.9180 | 0.9183 | 0.9180 | 0.9179 | 0.0189 |

The table reports actual predictions from the saved checkpoints on the official test set. Relevant figures: `results/figures/mlp_confusion_matrix.png`, `cnn_confusion_matrix.png`, `model_comparison.png`, and `*_training_curves.png`.

## 15. Model Comparison
The CNN achieved higher test accuracy (0.9180). Macro-F1 (0.9179) and class-level recall provide complementary evidence; see the JSON reports and confusion matrices for detailed errors.

## 16. Discussion
The CNN architecture can exploit local image patterns while the MLP treats each pixel as a separate input coordinate after flattening. Observed class confusions and performance differences must be interpreted from generated reports and matrices, not assumed in advance.

## 17. Limitations
Fashion-MNIST images are small, grayscale, and centered. The benchmark does not establish performance on natural product photography. The experiment uses one seeded split, a modest hyperparameter budget, and no augmentation; timing depends on hardware.

## 18. Future Improvements
Evaluate repeated seeds and confidence intervals, test controlled augmentation and learning-rate schedules, assess calibration, and collect a separate appropriately labeled real-photo evaluation set.

## 19. Conclusion
The CNN outperformed the MLP on the untouched official test set: the CNN achieved 91.80% accuracy and 91.79% macro-F1, compared with 88.00% accuracy and 87.84% macro-F1 for the MLP. These measured results support the CNN as the stronger of the two models in this experiment. The repository preserves the reproducible evaluation protocol, saved checkpoints, interpretable metrics, and local image inference.

## 20. References
1. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.
2. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278â€“2324.
3. Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*.
4. Krizhevsky, A., & Hinton, G. (2009). *Learning multiple layers of features from tiny images*. Technical report.

