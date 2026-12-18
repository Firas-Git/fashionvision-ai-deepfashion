"""Fashion-MNIST loading and deterministic train/validation split."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from .config import DATA_DIR, BATCH_SIZE, VALIDATION_SIZE, NUM_WORKERS, SEED

def get_transform():
    # Pixel values are mapped from [0,1] to approximately [-1,1].
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

def load_datasets(download=True, root=DATA_DIR):
    transform = get_transform()
    train = datasets.FashionMNIST(root=str(root), train=True, download=download, transform=transform)
    test = datasets.FashionMNIST(root=str(root), train=False, download=download, transform=transform)
    return train, test

def make_loaders(batch_size=BATCH_SIZE, validation_size=VALIDATION_SIZE, download=True, root=DATA_DIR, num_workers=NUM_WORKERS):
    train, test = load_datasets(download=download, root=root)
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(train, [len(train)-validation_size, validation_size], generator=generator)
    kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return DataLoader(train_subset, shuffle=True, **kwargs), DataLoader(val_subset, shuffle=False, **kwargs), DataLoader(test, shuffle=False, **kwargs)
