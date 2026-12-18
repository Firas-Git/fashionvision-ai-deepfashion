# Methodology

## Research design
This controlled supervised classification experiment compares an MLP and a custom CNN on the same Fashion-MNIST data partitions. Both architectures use identical preprocessing, optimizer, loss, batch size, epoch limit, and validation strategy. All weights start from random initialization; pretrained models are not used.

## Data protocol
`torchvision.datasets.FashionMNIST` loads the official 60,000-image training partition and 10,000-image test partition. A seeded `random_split` reserves 6,000 training-partition samples for validation; 54,000 remain for gradient updates. The test data is neither fit on nor used for model selection. Images become one-channel float tensors and are normalized with mean 0.5 and standard deviation 0.5.

## Models
The MLP flattens 28×28 images into 784 features, applies dense layers of widths 512 and 256 with ReLU and dropout, then emits ten logits. The CNN uses two convolutional blocks with 32 and 64 filters, batch normalization, ReLU and 2×2 max pooling. Its 7×7×64 representation feeds a 128-unit dense head with dropout and ten logits.

## Optimization and selection
Cross-entropy loss and Adam (learning rate 0.001) are used with batch size 128. Training runs for at most 10 epochs with validation-loss checkpointing and patience of three epochs. Seed 42 controls Python, NumPy, PyTorch, and the split. CUDA is selected automatically when available; Windows data loading defaults to zero workers.

## Evaluation
After model selection, each best checkpoint is evaluated on the official test partition. We report accuracy, macro precision, macro recall, macro F1, per-class scores, classification report, confusion matrix, and forward-pass inference time. These metrics are produced by actual model logits and stored in JSON. No manually entered performance values are used.
