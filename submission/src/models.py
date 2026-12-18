"""From-scratch MLP and convolutional classifier."""
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 10))
    def forward(self, x): return self.net(x)

class CNN(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64*7*7,128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128,10))
    def forward(self, x): return self.classifier(self.features(x))

def build_model(name):
    key=name.lower()
    if key == "mlp": return MLP()
    if key == "cnn": return CNN()
    raise ValueError(f"Unknown model {name!r}; choose 'mlp' or 'cnn'.")
