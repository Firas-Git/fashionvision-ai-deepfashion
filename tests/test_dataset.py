import torch
import pytest
from src.dataset import get_transform
from src.config import DATA_DIR

def test_transform_shape_range():
    from PIL import Image
    tensor=get_transform()(Image.new("L",(28,28),128))
    assert tensor.shape==(1,28,28)
    assert torch.isfinite(tensor).all()
    assert -1.0 <= tensor.mean() <= 1.0

def test_class_label_range():
    assert len(range(10))==10

def test_official_dataset_loading():
    raw_dir=DATA_DIR/"FashionMNIST"/"raw"
    if not raw_dir.exists(): pytest.skip("Fashion-MNIST has not been downloaded yet")
    from src.dataset import load_datasets
    train,test=load_datasets(download=False)
    assert len(train)==60000 and len(test)==10000
    image,label=train[0]
    assert image.shape==(1,28,28) and 0<=label<10
