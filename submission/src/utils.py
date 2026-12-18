"""Reproducibility, plotting, and serialization helpers."""
import json, random
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .config import SEED, FIGURES_DIR

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def ensure_dirs():
    for p in (FIGURES_DIR, FIGURES_DIR.parent / "metrics", FIGURES_DIR.parent / "predictions"):
        p.mkdir(parents=True, exist_ok=True)

def save_json(data, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")

def plot_history(history, name, output_dir=FIGURES_DIR):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"])+1)
    axes[0].plot(epochs, history["train_loss"], label="Train"); axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy"); axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], label="Train"); axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0,1)); axes[1].legend()
    fig.suptitle(f"{name} training history"); fig.tight_layout(); fig.savefig(output_dir/f"{name.lower()}_training_curves.png", dpi=160); return fig
