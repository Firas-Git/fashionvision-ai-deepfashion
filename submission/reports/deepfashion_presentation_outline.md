# Presentation Outline ? DeepFashion Experiments

1. **Project and scope** ? multi-task category and attribute prediction on official DeepFashion; preserve Fashion-MNIST as a separate experiment.
2. **Official benchmark and protocol** ? 289,222 partitioned images, 50 categories, 1,000 attributes; 209,222 train, 40,000 validation, and 40,000 test; full annotation lists aligned with `list_eval_partition.txt`.
3. **Data validation** ? both archives passed CRC checks; all partition paths and boxes validated. Seven unpartitioned images were excluded. Ten case-only path collisions were retained through explicit Windows aliases. The partial fine annotation package was not used.
4. **Models and training** ? MLP, custom CNN, and ResNet18, each initialized from scratch; 3 epochs, seed 42, batch size 32, CUDA RTX 3050. Validation loss selected checkpoints; test split used once for final metrics.
5. **Measured test comparison (40,000 images each)** ? MLP: 50.35% accuracy, 15.32% category macro-F1, 0.73% attribute micro-F1, 0.10% attribute macro-F1. Custom CNN: 42.42%, 8.02%, 0.96%, 0.06%. ResNet18: 67.16%, 27.49%, 3.87%, 0.44%.
6. **Interpretation** ? ResNet18 led this preliminary three-epoch comparison. Category macro-F1 trails accuracy, so category performance is uneven; attribute F1 is very low across 1,000 labels. These short runs are not converged or state-of-the-art claims.
7. **Application and OOD limitation** ? separate Fashion-MNIST/DeepFashion modes and checkpoint namespaces. Softmax confidence alone cannot establish that an arbitrary upload is a supported garment; use a labeled OOD collection to quantify rejection performance.
8. **Next work** ? longer training, category-wise error and imbalance analysis, attribute calibration, and a separate OOD benchmark. Exact metrics/history are saved under `results/deepfashion/`.
