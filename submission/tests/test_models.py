import torch
from src.models import MLP,CNN

def test_model_forward_shapes():
    x=torch.randn(4,1,28,28)
    for model in (MLP(),CNN()):
        assert model(x).shape==(4,10)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)>0
