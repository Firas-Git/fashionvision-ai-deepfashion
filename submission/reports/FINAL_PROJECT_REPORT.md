# FashionVision AI — Final Project Report

**Course:** Deep Learning & Computer Vision  
**Project type:** Two-stage image classification study and local inference application  
**Status:** Baselines completed; DeepFashion optimization remains future work.

## Abstract

FashionVision AI began as a controlled comparison of a multilayer perceptron (MLP) and a custom convolutional neural network (CNN) on Fashion-MNIST. It was extended into a separate multi-task experiment on the DeepFashion Category and Attribute Prediction benchmark. The DeepFashion task predicts one of 50 clothing categories and 1,000 binary attributes per image. MLP, custom CNN, and scratch-initialized ResNet18 baselines were trained for three epochs and evaluated on the official held-out test partition. ResNet18 performed best for category prediction in these short runs (67.16% accuracy, 27.49% macro-F1). Attribute prediction was weak for all three models (best micro-F1 3.87%). These are preliminary measurements, not converged benchmark claims.

## 1. Motivation and objectives

Fashion images vary in shape, pattern, texture, pose, and framing. This makes them useful for examining how architectural inductive bias affects visual recognition. The project has two objectives:

1. Compare dense and convolutional classifiers on a balanced, small-image, ten-class task.
2. Extend the pipeline to a larger real-world fashion benchmark with both single-label category classification and multi-label attribute prediction.

The project also provides a local Streamlit interface for checkpoint inference. It is an educational demonstration, not a production cataloguing or general out-of-distribution detection system.

## 2. Project evolution and separation

The original Fashion-MNIST work is preserved with its seven notebooks, MLP/CNN checkpoints, training histories, test metrics, predictions, and figures. The later DeepFashion extension uses separate datasets, checkpoint paths, result files, and seven supplemental notebooks. DeepFashion experiments do not reuse Fashion-MNIST weights or results.

## 3. Datasets and preprocessing

### Fashion-MNIST

Fashion-MNIST contains 70,000 grayscale 28×28 images in ten balanced classes: 60,000 official training examples and 10,000 official test examples. The project reserves 6,000 items from the official training partition for validation, leaving 54,000 for gradient updates. Inputs are converted to tensors and normalized from [0,1] to [-1,1].

### DeepFashion Category and Attribute Prediction

The official benchmark describes 289,222 images, 50 categories, 1,000 attributes, bounding boxes, and train/validation/test partitions. The project uses the full coarse annotations and the official partition: 209,222 training, 40,000 validation, and 40,000 test images. The partial fine-annotation package is not substituted. The local index validates the partition, aligned category/attribute/box rows, image paths, and Windows filename overrides. Seven unpartitioned archive images are excluded, and ten case-only filename collisions are preserved through path aliases.

The benchmark source is the [CUHK DeepFashion Category and Attribute Prediction page](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html). Dataset images and archives are not included in the submission copy. Users must obtain and use them under the source terms, which restrict use to non-commercial research purposes.

Images are opened as RGB, clipped to their annotated clothing bounding box, resized to 224×224, converted to tensors, and normalized with ImageNet channel statistics. Attribute values are 1 (present), -1 (absent), and 0 (unknown); unknown entries are masked from attribute loss and F1 calculation. The supplied package has no unknown entries, but the mask is implemented.

## 4. Multi-task learning formulation

For each DeepFashion image, the model produces category logits and 1,000 attribute logits. Category classification uses categorical cross-entropy. Attribute prediction uses binary cross-entropy with logits, averaged over known labels. The combined objective is the unweighted sum of category and attribute losses. Inference applies softmax to category logits and sigmoid to attribute logits. Baseline attribute F1 uses a fixed 0.5 threshold. A separate diagnostic searches an attribute threshold on validation data only; those validation values are not test results.

## 5. Architectures

- **MLP:** Adaptive average pooling reduces the RGB input to 16×16, followed by a flattened dense encoder (512 and 256 hidden units with ReLU/dropout) and separate 50-category and 1,000-attribute heads. It is a dense baseline that loses much of the original spatial detail.
- **Custom CNN:** Three convolutional blocks use 32, 64, and 128 channels with batch normalization, ReLU, and max pooling, followed by global adaptive pooling and separate task heads.
- **ResNet18:** A standard ResNet18 backbone initialized from random weights (no ImageNet pretraining) feeds separate category and attribute linear heads.

The original Fashion-MNIST MLP flattens 784 pixels into dense layers of 512 and 256 units. Its CNN uses two convolutional blocks (32 and 64 filters) and a 128-unit classification layer. Both output ten class logits.

## 6. Training methodology

The DeepFashion baselines used seed 42, batch size 32, three epochs, AdamW with learning rate 3×10⁻⁴ and weight decay 10⁻⁴, and CUDA on the local RTX 3050 Laptop GPU. Each model was trained from scratch. Validation combined loss selected each saved checkpoint. The official test partition was reserved for final evaluation and was not used for checkpoint or threshold selection.

These runs were short by design and do not establish convergence. Histories contain per-epoch training and validation losses and metrics. The training code does not enable deterministic CUDA algorithms or capture every RNG state; bitwise reproducibility is not guaranteed. Histories also do not preserve every run setting, so a fresh run reproduces the workflow but may not exactly reproduce identical weights or scores.

## 7. Experimental protocol and metrics

Category metrics are accuracy and macro-F1. Accuracy weights each example equally and therefore reflects the observed class support. Macro-F1 averages the F1 of all 50 label IDs equally, assigning zero to unsupported/undefined labels. The official partition has four category IDs with zero examples in each of the supplied train, validation, and test splits; among represented train categories, counts range from 11 to 52,138 (about 4,740:1). This support pattern helps explain why macro-F1 is much lower than accuracy and why some categories cannot be learned or evaluated from the supplied split.

Attribute micro-F1 aggregates known-label true/false positives and negatives. Attribute macro-F1 averages per-attribute F1, using zero where a column has no positive or predicted-positive examples. Training positives range from 28 to 27,055 per attribute, and 314 attributes have fewer than 100 positive training examples. This extreme imbalance, the short training duration, and the fixed 0.5 decision threshold are plausible contributors to weak attribute scores; the experiments do not isolate their individual causal effects.

## 8. Results

### DeepFashion full-test baseline comparison

| Model | Best epoch | Test images | Category accuracy | Category macro-F1 | Attribute micro-F1 | Attribute macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 3 | 40,000 | 50.35% | 15.32% | 0.73% | 0.10% |
| Custom CNN | 3 | 40,000 | 42.42% | 8.02% | 0.96% | 0.06% |
| ResNet18 | 3 | 40,000 | 67.16% | 27.49% | 3.87% | 0.44% |

ResNet18 is the strongest of the three available short baseline runs for category prediction. Its category macro-F1 remains far below accuracy, reflecting severe imbalance and absent category support. Attribute prediction remains poor: even the best baseline has 3.87% micro-F1 and 0.44% macro-F1 at the fixed 0.5 threshold. No optimization run has produced a stronger measured model, so ResNet18 is the best available baseline—not a proven final optimum.

### Original Fashion-MNIST comparison

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| MLP | 88.00% | 87.84% |
| Custom CNN | 91.80% | 91.79% |

These values are retained from the original saved checkpoint evaluation and remain separate from DeepFashion results.

## 9. Application demonstration

The executed 14-section presentation notebook `submission/notebooks/DeepFashion_Complete_Project.ipynb` consolidates saved DeepFashion results and actual local image demonstrations. The Streamlit app has separate Fashion-MNIST and DeepFashion modes and loads checkpoints from their respective directories. Fashion-MNIST uses validation-calibrated confidence and feature-distance screening with explicit OOD caveats. DeepFashion category and attribute names are read from the selected checkpoint, so inference can run without the raw dataset or annotation files. If annotations are installed, the app verifies the checkpoint label maps against them.

Training and benchmark evaluation crop images using supplied bounding boxes. An arbitrary upload has no such annotation, so the app resizes the full uploaded image. The app displays this limitation and does not claim equivalent preprocessing or reliable OOD detection for DeepFashion.

## 10. Limitations and future work

- DeepFashion results are three-epoch preliminary baselines, not converged results.
- Category support is highly skewed and four category IDs are absent from each supplied split.
- Attribute prediction is weak; rare labels, loss weighting, sampling, and calibration require controlled investigation.
- Test attribute F1 is reported at a fixed 0.5 threshold. Validation-only threshold analyses must remain clearly separated from test reporting.
- Full-image uploads differ from the annotated-box training/evaluation inputs.
- Exact CUDA determinism and complete experiment configuration capture are not implemented.
- The current phase-two diagnostics are incomplete; no longer optimization run is presented.
- A portable extraction workflow is not included. The local validation script checks prepared files without downloading or extracting them.
- The OOD photo set is a small smoke test, not a representative OOD benchmark.

Future work should first improve and document data preparation, then run controlled longer experiments using validation-only model selection and threshold calibration. Report per-category/per-attribute results and class support, preserve complete run configurations, and evaluate uploads with a documented crop protocol and a broader labeled OOD set.

## 11. Reproducibility and setup

Use Windows and Python 3.11.9. Install `requirements.txt`; choose a matching CUDA-enabled PyTorch build from the official PyTorch installation selector. The curated package contains no raw DeepFashion images or archives. Obtain the official resources under the benchmark terms, prepare the documented local structure, and run:

```powershell
python scripts/validate_deepfashion.py
python -m pytest -q
python -m compileall -q src app scripts run_project.py
streamlit run app/streamlit_app.py
```

The validator does not download data. For new training runs, use `python scripts/run_deepfashion.py train --model resnet18 --epochs 3 --batch-size 32 --workers 6 --run-name resnet18_reproduction`, then the corresponding `evaluate` command with the same model and run name. Use unique run names so preserved baseline artifacts are not replaced. See `data/README.md` and the audit for manual preparation requirements.

## References

1. Liu, Z. et al. (2016). *DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations*. CVPR. [Official benchmark page](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html).
2. Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.
3. He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
