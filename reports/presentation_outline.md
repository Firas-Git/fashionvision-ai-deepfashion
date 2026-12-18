# Presentation outline (14 slides)

1. **Title and team** — FashionVision AI; course and author details.
2. **Motivation** — Why consistent clothing image classification matters.
3. **Problem definition** — Ten-class supervised image classification; input and output examples.
4. **Project objectives** — Explore, model, compare, evaluate, demonstrate.
5. **Fashion-MNIST dataset** — 70,000 images, 28×28 grayscale; show `results/figures/class_examples.png`.
6. **Exploratory analysis** — Class balance and pixel-intensity distribution (`notebook 02`).
7. **Preprocessing and protocol** — Tensor conversion, normalization, seeded 54k/6k split, untouched 10k test set.
8. **MLP baseline** — Flattening and dense-layer diagram; parameter count from notebook 04.
9. **CNN architecture** — Convolutions, feature maps, pooling, classifier head.
10. **Training procedure** — Adam, cross-entropy, batch size 128, early stopping; learning curves.
11. **Evaluation metrics** — Accuracy, macro metrics, confusion matrix definition.
12. **Results** — MLP: 88.00% test accuracy and 87.84% macro-F1; CNN: 91.80% test accuracy and 91.79% macro-F1. Show `results/figures/model_comparison.png`.
13. **Error analysis and limitations** — Shirt is the most challenging class for both models. MLP Shirt recall is 59.4%; CNN improves it to 75.8%, but still confuses Shirts with T-shirts/tops (79 cases), Pullovers (59), and Coats (57). Use the CNN confusion matrix and representative errors; discuss domain shift to real photos.
14. **Conclusion and future work** — The CNN is stronger on this test set; discuss augmentation, calibration, repeated runs, and external validation.
