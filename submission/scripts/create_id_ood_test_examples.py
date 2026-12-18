"""Export one held-out validation example for OOD smoke tests (no test data)."""
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.datasets import FashionMNIST
from torch.utils.data import random_split
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import CLASS_NAMES, DATA_DIR, SEED, VALIDATION_SIZE

dataset=FashionMNIST(str(DATA_DIR),train=True,download=False)
train_subset,validation_subset=random_split(
    dataset,[len(dataset)-VALIDATION_SIZE,VALIDATION_SIZE],
    generator=torch.Generator().manual_seed(SEED),
)
validation_indices=np.asarray(validation_subset.indices)
labels=dataset.targets.numpy()
out=ROOT/"tests"/"fixtures"/"fashion_mnist"
out.mkdir(parents=True,exist_ok=True)
for class_name,label in (("sneaker",7),("dress",3),("bag",8)):
    match=validation_indices[labels[validation_indices]==label][0]
    path=out/f"{class_name}.png"
    if path.exists():
        print(f"Keeping existing {path}")
        continue
    Image.fromarray(dataset.data[int(match)].numpy(),mode="L").save(path)
    print(f"Saved validation {CLASS_NAMES[label]} example: {path}")
